//! Fixed controls, script routing and the cost of spending corrections selectively.
#![forbid(unsafe_code)]
mod metered;
mod revised;
mod workload;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{
    Estimator as Base, Mode as Budget,
    block::Block,
    boundary::Boundary,
    han::scan::{Cached, ENTRIES},
    han::{FIELDS, Linear, Rates},
    policy::Policy,
};

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let shared = read("machine-block");
    let direct = read("quick-direct");
    let bits = read("han/pairs");
    let params = read("han/linear");
    let rates = Rates::new(&bits);
    let joint = Linear::new(&params[2 * (FIELDS + 1)..]);
    let mut entries = vec![0; ENTRIES];
    let cached = Cached::new(rates, joint, entries.as_mut_slice().try_into().unwrap());
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let blocks = Block::<{ 1 << 20 }, 2, 4>::new(base, &fixed, &shared);
    let one = Boundary::<0, 1, { 1 << 24 }, 1>::new(base, &direct);
    let policy = Policy::new(base, &fixed, &extra, &shared, rates, joint);
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let balanced = |s: &str| candidate.tokens(s, Mode::Balanced);
    let middle = |s: &str| blocks.tokens::<4>(s, Budget::Balanced.payload(s.len()).max(4096));
    let cheap = |s: &str| one.tokens::<2, true, 32>(s, 4096);
    let switch = |s: &str| if s.len() <= 128 { middle(s) } else { cheap(s) };
    let selected = |s: &str| policy.balanced::<true>(s);
    let detailed = |s: &str| policy.balanced::<false>(s);
    let route2 = |s: &str| rates.sample::<true, 2048>(s);
    let route4 = |s: &str| rates.sample::<true, 4096>(s);
    let scalar = |s: &str| {
        cached
            .tokens::<2048, false>(s)
            .unwrap_or_else(|| policy.sparse(s))
    };
    let grouped = |s: &str| {
        cached
            .tokens::<2048, true>(s)
            .unwrap_or_else(|| policy.sparse(s))
    };
    let combined = |s: &str| policy.combine::<false>(s, cached.tokens::<4096, true>(s));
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
        ("direct4", &cheap),
        ("through128", &switch),
        ("next_fast", &fast),
        ("blocks", &middle),
        ("next_balanced", &balanced),
        ("sparse", &|s| policy.sparse(s)),
        ("policy_fast", &|s| policy.fast(s)),
        ("dense", &|s| policy.dense(s)),
        ("policy_shared", &selected),
        ("policy_detailed", &detailed),
        ("selective", &|s| policy.selective(s)),
        ("fast_cached", &scalar),
        ("fast_grouped", &grouped),
        ("detailed_grouped", &combined),
        ("route_fast", &|s| 1 + u64::from(route2(s).is_some())),
        ("route_balanced", &|s| 1 + u64::from(route4(s).is_some())),
        ("han2", &|s| {
            route2(s).map_or_else(|| fast(s), |x| joint.count(x, s.len()))
        }),
        ("han4", &|s| {
            route4(s).map_or_else(|| balanced(s), |x| joint.count(x, s.len()))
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
    if args.peek().is_some_and(|arg| arg == "--workload") {
        assert_eq!(kind, "exact");
        return workload::run(ops);
    }
    metered::serve(args, ops, |texts| {
        assert_eq!(candidate.family(), base.family());
        for text in texts {
            let s = text.as_str();
            assert_eq!(candidate.estimate(s, Mode::Balanced).tokens, balanced(s));
            let mut stream = candidate.session();
            let count = stream.push(s).unwrap();
            assert_eq!(stream.estimate().tokens, count);
            if s.len() <= 2048 {
                assert_eq!(count, fast(s));
                assert_eq!(count, policy.sparse(s));
            }
            if s.len() <= 4096 {
                assert_eq!(policy.dense(s), balanced(s));
            }
            let first = route2(s).map_or_else(|| policy.sparse(s), |x| joint.count(x, s.len()));
            assert_eq!(first, policy.fast(s));
            let expected = route2(s).map(|x| joint.count(x, s.len()));
            assert_eq!(cached.tokens::<2048, false>(s), expected);
            assert_eq!(cached.tokens::<2048, true>(s), expected);
            assert_eq!(
                cached.tokens::<4096, true>(s),
                route4(s).map(|x| joint.count(x, s.len()))
            );
            assert_eq!(scalar(s), first);
            assert_eq!(grouped(s), first);
            assert_eq!(combined(s), detailed(s));
            if let Some(sample) = route4(s) {
                let han = joint.count(sample, s.len());
                let value = if s.len() <= 4096 {
                    han
                } else {
                    let anchor = balanced(s);
                    let total = han + anchor;
                    let mean = (total / 2) + u64::from(total % 4 == 3);
                    anchor.min(mean)
                };
                assert_eq!(selected(s), value);
                assert_eq!(detailed(s), value);
            } else {
                assert_eq!(detailed(s), policy.dense(s));
                let ordinary = if (129..8192).contains(&s.len()) {
                    middle(s)
                } else {
                    detailed(s)
                };
                assert_eq!(selected(s), ordinary);
            }
        }
    });
}
