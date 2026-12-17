//! Decision experiment. A miss outside the exact band remains possible.
//! This only measures raw text in the lab. Never use it as a hard guard.
#![forbid(unsafe_code)]
mod latency;
mod metered;
mod revised;

use metered::Operation;
use revised::{Estimator, Mode};
use std::{fs, path::Path};
use tocolo::{Counter, Options};
use tocolo_light::v2::{
    Estimator as Base,
    han::{FIELDS, Linear, Rates},
    policy::Policy,
};

/// Retry if the estimate lies within 10 percent of a token budget.
/// The exact call must stay lazy, even for the cheapest length controls.
#[inline]
fn checked(estimate: u64, budget: u64, exact: impl FnOnce() -> u64) -> u64 {
    if estimate.abs_diff(budget) <= budget / 10 {
        exact()
    } else {
        estimate
    }
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let spec = args.next().unwrap();
    let model = spec.strip_prefix("exact:").unwrap();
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
    let candidate = Estimator::calibrated(base.family(), &fixed, &extra);
    let policy = Policy::new(base, &fixed, &extra, &shared, rates, joint);
    let cache = dir.ancestors().nth(2).unwrap().join("assets");
    let regular = Counter::new(
        model,
        Options {
            cache: Some(&cache),
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(regular.text_quality().to_string(), "exact");

    let bytes = |s: &str| s.len().div_ceil(4) as u64;
    let chars = |s: &str| s.chars().count().div_ceil(4) as u64;
    let fast = |s: &str| candidate.tokens(s, Mode::Fast);
    let detail = |s: &str| candidate.tokens(s, Mode::Balanced);
    let select = |s: &str| policy.selective(s);
    let exact = |s: &str| regular.text_tokens(s).unwrap();
    let ops: &[Operation] = &[
        ("bytes4", &bytes),
        ("chars4", &chars),
        ("next_fast", &fast),
        ("selective", &select),
        ("next_balanced", &detail),
        ("regular", &exact),
        ("bytes4_128", &|s| checked(bytes(s), 128, || exact(s))),
        ("chars4_128", &|s| checked(chars(s), 128, || exact(s))),
        ("next_fast_128", &|s| checked(fast(s), 128, || exact(s))),
        ("selective_128", &|s| checked(select(s), 128, || exact(s))),
        ("next_balanced_128", &|s| {
            checked(detail(s), 128, || exact(s))
        }),
        ("bytes4_512", &|s| checked(bytes(s), 512, || exact(s))),
        ("chars4_512", &|s| checked(chars(s), 512, || exact(s))),
        ("next_fast_512", &|s| checked(fast(s), 512, || exact(s))),
        ("selective_512", &|s| checked(select(s), 512, || exact(s))),
        ("next_balanced_512", &|s| {
            checked(detail(s), 512, || exact(s))
        }),
        ("bytes4_8192", &|s| checked(bytes(s), 8192, || exact(s))),
        ("chars4_8192", &|s| checked(chars(s), 8192, || exact(s))),
        ("next_fast_8192", &|s| checked(fast(s), 8192, || exact(s))),
        ("selective_8192", &|s| checked(select(s), 8192, || exact(s))),
        ("next_balanced_8192", &|s| {
            checked(detail(s), 8192, || exact(s))
        }),
    ];
    if args.next_if(|s| s == "--latency").is_some() {
        latency::serve(args, ops);
        return;
    }
    metered::serve(args, ops, |texts| {
        assert_eq!(base.family(), candidate.family());
        for s in texts {
            assert_eq!(candidate.estimate(s, Mode::Balanced).tokens, detail(s));
            let mut stream = candidate.session();
            let count = stream.push(s).unwrap();
            assert_eq!(stream.estimate().tokens, count);
            if s.len() <= 2048 {
                assert_eq!(fast(s), count);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_band_uses_exact_counts_only_inside() {
        for budget in [128, 512, 8192] {
            for n in 0..=budget * 2 {
                let mut called = false;
                let count = checked(n, budget, || {
                    called = true;
                    u64::MAX
                });
                assert_eq!(called, (9 * budget..=11 * budget).contains(&(10 * n)));
                assert_eq!(count, if called { u64::MAX } else { n });
            }
        }
        assert_eq!(checked(u64::MAX, 512, || panic!()), u64::MAX);
    }
}
