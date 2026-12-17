//! Stratified expansion versus fixed budgets on complete UTF-8 contexts.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{Estimator as Base, Mode as Budget, boundary::Boundary};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let pair = Boundary::<{ 1 << 20 }, 1, { 1 << 24 }, 1>::new(base, &fixed);
    let budget = |s: &str, k| pair.tokens::<2, true, 32>(s, k);
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let balanced = |s: &str| candidate.tokens(s, Mode::Balanced);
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
        ("v2fast", &|s| base.with_mode(Budget::Fast).tokens(s)),
        ("v2balanced", &|s| base.tokens(s)),
        ("fixed512", &|s| budget(s, 512)),
        ("fixed1024", &|s| budget(s, 1024)),
        ("next_fast", &fast),
        ("fixed4096", &|s| budget(s, 4096)),
        ("fixed8192", &|s| budget(s, 8192)),
        ("next_balanced", &balanced),
        ("stop2", &|s| pair.progressive::<2>(s).0),
        ("stop3", &|s| pair.progressive::<3>(s).0),
        ("stop4", &|s| pair.progressive::<4>(s).0),
        ("budget2", &|s| pair.progressive::<2>(s).1 as u64),
        ("budget3", &|s| pair.progressive::<3>(s).1 as u64),
        ("budget4", &|s| pair.progressive::<4>(s).1 as u64),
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
            assert_eq!(candidate.estimate(s, Mode::Balanced).tokens, balanced(s));
            assert_eq!(budget(s, 2048), fast(s));
            let mut session = candidate.session();
            let full = session.push(s).unwrap();
            assert_eq!(session.estimate().tokens, full);
            if s.len() <= 2048 {
                assert_eq!(full, fast(s));
            }
            let fixed = budget(s, 4096);
            let mut previous = pair.progressive::<0>(s);
            assert_eq!(previous, (fixed, s.len().min(4096)));
            for current in [
                pair.progressive::<2>(s),
                pair.progressive::<3>(s),
                pair.progressive::<4>(s),
            ] {
                assert!(current.1 <= previous.1);
                if current.1 == previous.1 {
                    assert_eq!(current, previous);
                } else {
                    assert!(s.len() >= 4101);
                    assert!(matches!(current.1, 512 | 1024 | 2048));
                }
                previous = current;
            }
        }
    });
}
