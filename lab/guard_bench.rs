//! Guard the script-specific path without changing the reference worker.
#![forbid(unsafe_code)]
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    guard::{Guard, suspect},
    han::{
        FIELDS, Linear, Rates,
        scan::{Cached, ENTRIES},
    },
    policy::Policy,
};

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
    let shared = read("machine-block");
    let bits = read("han/pairs");
    let params = read("han/linear");
    let rates = Rates::new(&bits);
    let joint = Linear::new(&params[2 * (FIELDS + 1)..]);
    let mut entries = vec![0; ENTRIES];
    let cached = Cached::new(rates, joint, entries.as_mut_slice().try_into().unwrap());
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let policy = Policy::new(base, &fixed, &extra, &shared, rates, joint);
    let q = Guard {
        policy,
        rates,
        joint,
        cached,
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
        ("next_fast", &|s| candidate.tokens(s, Mode::Fast)),
        ("next_balanced", &|s| candidate.tokens(s, Mode::Balanced)),
        ("sparse", &|s| q.policy.sparse(s)),
        ("dense", &|s| q.policy.dense(s)),
        ("policy_fast", &|s| q.policy.fast(s)),
        ("policy_detailed", &|s| q.policy.balanced::<false>(s)),
        ("selective", &|s| q.policy.selective(s)),
        ("coverage_fast", &|s| q.coverage::<true>(s)),
        ("coverage", &|s| q.coverage::<false>(s)),
        ("consensus", &|s| q.compare(s)),
        ("veto", &|s| q.protected::<false, false, false>(s)),
        ("split_fast", &|s| q.protected::<true, true, false>(s)),
        ("split", &|s| q.protected::<false, true, false>(s)),
        ("adaptive", &|s| q.adaptive(s)),
        ("split_fast_cached", &|s| q.protected::<true, true, true>(s)),
        ("split_cached", &|s| q.protected::<false, true, true>(s)),
        ("route_fast", &|s| {
            1 + u64::from(rates.sample::<true, 2048>(s).is_some())
        }),
        ("route_balanced", &|s| {
            1 + u64::from(rates.sample::<true, 4096>(s).is_some())
        }),
        ("possible", &|s| 1 + u64::from(suspect(s, 4096))),
        ("regular", &|s| {
            reference.as_ref().unwrap().text_tokens(s).unwrap()
        }),
    ];
    metered::serve(args, ops, |texts| {
        assert_eq!(candidate.family(), base.family());
        for s in texts {
            let mut stream = candidate.session();
            let prefix = stream.push(s).unwrap();
            assert_eq!(stream.estimate().tokens, prefix);
            if s.len() <= 2048 {
                assert_eq!(candidate.tokens(s, Mode::Fast), prefix);
            }
            assert_eq!(
                candidate.estimate(s, Mode::Balanced).tokens,
                candidate.tokens(s, Mode::Balanced)
            );
            let f = q.protected::<true, true, true>(s);
            let b = q.protected::<false, true, true>(s);
            assert_eq!(f, q.protected::<true, true, false>(s));
            assert_eq!(b, q.protected::<false, true, false>(s));
            if s.len() > 2048 || s.is_ascii() {
                assert_eq!(f, q.policy.fast(s));
            }
            if s.len() > 4096 || s.is_ascii() {
                assert_eq!(b, q.policy.balanced::<false>(s));
            }
            for value in [
                f,
                b,
                q.compare(s),
                q.protected::<false, false, false>(s),
                q.adaptive(s),
            ] {
                assert_eq!(value == 0, s.is_empty());
                assert!(value <= s.len() as u64);
            }
        }
    });
}
