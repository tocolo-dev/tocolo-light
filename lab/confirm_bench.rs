//! Test additional synthetic calibration and the family-specific digit guard.
#![forbid(unsafe_code)]
mod metered;
mod packed;
mod revised;

use metered::Operation;
use packed::Packed;
use revised::{Estimator, Mode, original};
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{
    Estimator as Base, Mode as Budget, block::Block, boundary::Boundary, fold::Scan,
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let control = read("technical-corrected");
    let control_extra = read("technical-delta");
    let residual = read("machine-only-delta");
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let tags = read("machine-block");
    let route = Estimator::calibrated(base.family(), &control, &control_extra);
    let partial = Estimator::calibrated(base.family(), &control, &residual);
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let source = original::Estimator::calibrated(base.family(), &fixed, &extra);
    let pair = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &fixed);
    let word = Scan::new(base, Packed::<false>::new(&fixed, &extra));
    let mask = Scan::new(base, Packed::<true>::new(&fixed, &extra));
    let blocks = Block::<{ 1 << 20 }, 2, 4>::new(base, &fixed, &tags);
    let scalar = Block::<{ 1 << 20 }, 2>::new(base, &fixed, &tags);
    let cap = |s: &str| Budget::Balanced.payload(s.len()).max(4096);
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let balanced = |s: &str| candidate.tokens(s, Mode::Balanced);
    let full = |s: &str| pair.tokens::<2, true, 64>(s, cap(s));
    let middle = |s: &str, limit: usize| {
        if s.len() <= limit || s.len() >= 8192 {
            balanced(s)
        } else {
            full(s)
        }
    };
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
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("routed_fast", &|s| route.tokens(s, Mode::Fast)),
        ("routed_balanced", &|s| route.tokens(s, Mode::Balanced)),
        ("residual", &|s| partial.tokens(s, Mode::Balanced)),
        ("next_fast", &fast),
        ("next_balanced", &balanced),
        ("full_pair", &full),
        ("limit96", &|s| middle(s, 96)),
        ("limit128", &|s| middle(s, 128)),
        ("blocks", &|s| blocks.tokens::<4>(s, cap(s))),
        ("hybrid", &|s| {
            if s.len() <= 128 || s.len() >= 8192 {
                balanced(s)
            } else {
                blocks.tokens::<4>(s, cap(s))
            }
        }),
        ("word", &|s| word.tokens::<8>(s, cap(s))),
        ("mask", &|s| mask.tokens::<8>(s, cap(s))),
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
        assert_eq!(candidate.family(), base.family());
        for s in texts {
            for mode in [Mode::Fast, Mode::Balanced] {
                let item = candidate.estimate(s, mode);
                assert_eq!(item.tokens, candidate.tokens(s, mode));
                assert_eq!(item.tokens, source.tokens(s, mode));
                assert_eq!(item.total_bytes, s.len());
                assert_eq!(item.family, base.family());
                assert!(item.method.starts_with("light-revised-"));
                assert_eq!(item.quality, "estimate");
            }
            let z = balanced(s);
            assert_eq!(word.tokens::<8>(s, cap(s)), z);
            assert_eq!(mask.tokens::<8>(s, cap(s)), z);
            assert_eq!(scalar.tokens::<4>(s, cap(s)), blocks.tokens::<4>(s, cap(s)));
            let mut session = candidate.session();
            let (a, b) = s.split_at(s.floor_char_boundary(s.len() / 2));
            session.push(a).unwrap();
            let n = session.push(b).unwrap();
            assert_eq!(session.estimate().tokens, n);
            assert_eq!(session.estimate().total_bytes, s.len());
            if s.len() <= 2048 {
                assert_eq!(n, fast(s));
                assert_eq!(n, full(s));
            }
        }
    });
}
