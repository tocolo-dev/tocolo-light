//! Preserve the existing estimates and test additional character-level routes.
#![forbid(unsafe_code)]
mod han_calibrate;
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::v2::{
    Estimator as Base,
    han::{FIELDS, Linear, Rates},
};

fn main() {
    let mut args = std::env::args().skip(1);
    let spec = args.next().unwrap();
    let (kind, model) = spec.split_once(':').unwrap();
    assert!(matches!(kind, "probe" | "features" | "light" | "exact"));
    let base = Base::new(model).unwrap();
    let family = base.family().name();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let home = dir.join("han");
    let reference = matches!(kind, "probe" | "exact").then(|| {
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
    if kind == "probe" {
        return han_calibrate::probe(&home, reference.as_ref().unwrap());
    }
    let words = fs::read(home.join(format!("pairs-{family}.bin"))).unwrap();
    let rates = Rates::new(&words);
    if kind == "features" {
        return han_calibrate::features(&home, rates);
    }
    let coefficients = fs::read(home.join(format!("linear-{family}.bin"))).unwrap();
    let (a, b) = coefficients.split_at(2 * (FIELDS + 1));
    let isolated = Linear::new(a);
    let joint = Linear::new(b);
    let read = |k| fs::read(dir.join(format!("{k}-{family}.bin"))).unwrap();
    let fixed = read("machine-corrected");
    let extra = read("machine-delta");
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let balanced = |s: &str| candidate.tokens(s, Mode::Balanced);
    let han_fast = |s: &str| {
        rates
            .sample::<true, 2048>(s)
            .map_or_else(|| fast(s), |x| joint.count(x, s.len()))
    };
    let han_balanced = |s: &str| {
        rates
            .sample::<true, 4096>(s)
            .map_or_else(|| balanced(s), |x| joint.count(x, s.len()))
    };
    let blend = |s: &str| {
        let n = balanced(s);
        let Some(x) = rates.sample::<true, 4096>(s) else {
            return n;
        };
        let sum = n + joint.count(x, s.len());
        // Round a half to even to avoid adding a systematic half-token bias.
        (sum >> 1) + u64::from(sum & 3 == 3)
    };
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("next_fast", &fast),
        ("next_balanced", &balanced),
        ("solo", &|s| {
            rates
                .sample::<false, 2048>(s)
                .map_or_else(|| fast(s), |x| isolated.count(x, s.len()))
        }),
        ("pair512", &|s| {
            rates
                .sample::<true, 512>(s)
                .map_or_else(|| fast(s), |x| joint.count(x, s.len()))
        }),
        ("pair1024", &|s| {
            rates
                .sample::<true, 1024>(s)
                .map_or_else(|| fast(s), |x| joint.count(x, s.len()))
        }),
        ("han_fast", &han_fast),
        ("han_balanced", &han_balanced),
        ("blend", &blend),
        ("route_fast", &|s| {
            1 + u64::from(rates.sample::<true, 2048>(s).is_some())
        }),
        ("route_balanced", &|s| {
            1 + u64::from(rates.sample::<true, 4096>(s).is_some())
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
        assert_eq!(candidate.family(), base.family());
        for s in texts {
            assert_eq!(candidate.estimate(s, Mode::Balanced).tokens, balanced(s));
            let mut session = candidate.session();
            let z = session.push(s).unwrap();
            assert_eq!(session.estimate().tokens, z);
            if s.len() <= 2048 {
                assert_eq!(z, fast(s));
            }
            let lite = rates.sample::<true, 2048>(s);
            let full = rates.sample::<true, 4096>(s);
            assert_eq!(lite.is_some(), rates.sample::<false, 2048>(s).is_some());
            if s.len() <= 2048 {
                assert_eq!(lite, full);
            }
            if lite.is_none() {
                assert_eq!(han_fast(s), fast(s));
            }
            if full.is_none() {
                assert_eq!(han_balanced(s), balanced(s));
                assert_eq!(blend(s), balanced(s));
            }
        }
    });
}
