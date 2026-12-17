//! Private lab workspace, with the pinned Tocolo export and the public Light crate.
//! Input decoding, correctness checks, model resolution and warmup are outside the timer.
use std::{hint::black_box, time::Instant};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::{Estimator, Mode, v2};

type Operation<'a> = (&'static str, &'a dyn Fn(&str) -> u64);

fn batch(texts: &[String], op: &dyn Fn(&str) -> u64, repetitions: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..repetitions {
        for t in texts {
            black_box(op(black_box(t.as_str())));
        }
    }
    start.elapsed().as_nanos()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let trials: usize = args.next().unwrap().parse().unwrap();
    let model = args.next().unwrap();
    let quality = args.next().unwrap();
    let cache = std::env::var_os("LIGHT_ASSETS").map(std::path::PathBuf::from);
    let regular = Counter::new(
        &model,
        Options {
            cache: cache.as_deref(),
            exact_text: quality == "exact",
        },
    )
    .unwrap();
    assert_eq!(regular.text_quality().to_string(), quality);
    let old = Estimator::new(&model).unwrap();
    let old_tiny = old.with_mode(Mode::Tiny);
    let counter = v2::Estimator::from_family(old.family());
    let tiny = counter.with_mode(v2::Mode::Tiny);
    let fast = counter.with_mode(v2::Mode::Fast);
    let full = counter.with_mode(v2::Mode::Full);
    let ops: &[Operation] = &[
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("v1tiny", &|s| old_tiny.tokens(s)),
        ("v1", &|s| old.tokens(s)),
        ("tiny", &|s| tiny.tokens(s)),
        ("fast", &|s| fast.tokens(s)),
        ("balanced", &|s| counter.tokens(s)),
        ("full", &|s| full.tokens(s)),
        ("regular", &|s| regular.text_tokens(s).unwrap()),
        ("sampled", &|s| {
            regular
                .estimate_sampled(s, SampleOptions::default())
                .unwrap()
                .tokens
        }),
    ];
    for name in args {
        let texts: Vec<String> = serde_json::from_slice(&std::fs::read(&name).unwrap()).unwrap();
        assert!(!texts.is_empty());
        let mut counts = std::collections::BTreeMap::new();
        let mut batch_sizes = Vec::new();
        let mut times = std::collections::BTreeMap::new();
        for (key, f) in ops {
            counts.insert(*key, texts.iter().map(|s| f(s)).collect::<Vec<_>>());
            let mut n = 1;
            while batch(&texts, *f, n) < 2_000_000 {
                n *= 2;
            }
            batch_sizes.push(n);
            times.insert(*key, Vec::new());
        }
        // Alternate the starting operation to spread the effects of drift.
        for trial in 0..trials {
            for j in 0..ops.len() {
                let k = (j + trial) % ops.len();
                let (key, f) = ops[k];
                let n = batch_sizes[k];
                let v = batch(&texts, f, n) as f64 / (n * texts.len()) as f64;
                times.get_mut(key).unwrap().push(v);
            }
        }
        let payload: Vec<_> = texts
            .iter()
            .map(|s| counter.estimate(s).sampled_bytes)
            .collect();
        let bytes: usize = texts.iter().map(|s| s.len()).sum();
        let fallbacks = texts
            .iter()
            .filter(|s| {
                regular
                    .estimate_sampled(s, SampleOptions::default())
                    .unwrap()
                    .exact_fallback
            })
            .count();
        println!(
            "{}",
            serde_json::json!({"file":name,"profile":model,"method":regular.text_method(),"bytes":bytes,"counts":counts,"payload":payload,"times":times,"passes":batch_sizes,"fallbacks":fallbacks})
        );
    }
}
