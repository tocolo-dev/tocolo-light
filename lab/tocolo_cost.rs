//! Compiled in a private offline workspace containing both libraries.
//! Keep the dispatch outside the timed loop, including the length baselines.
use std::{
    hint::black_box,
    time::{Duration, Instant},
};
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::{Estimator, Mode};

fn time(texts: &[String], repeats: usize, f: impl Fn(&str) -> u64) -> Duration {
    let started = Instant::now();
    for _ in 0..repeats {
        for s in texts {
            black_box(f(black_box(s.as_str())));
        }
    }
    started.elapsed()
}

fn main() {
    let counter = Counter::new("gpt-4o", Options::default()).unwrap();
    assert_eq!(counter.text_method(), "o200k_base");
    let matched = SampleOptions {
        window_bytes: 64,
        min_strata: 16,
        max_strata: 16,
        ..Default::default()
    };
    let light = Estimator::new("gpt-4o").unwrap();
    let tiny = light.with_mode(Mode::Tiny);
    let fast = light.with_mode(Mode::Fast);
    let full = light.with_mode(Mode::Full);
    let names = [
        "bytes4",
        "chars4",
        "tiny",
        "fast",
        "balanced",
        "full",
        "regular",
        "sampled",
        "sampled1024",
    ];
    for filename in std::env::args().skip(1) {
        let texts: Vec<String> = serde_json::from_slice(&std::fs::read(filename).unwrap()).unwrap();
        assert!(!texts.is_empty());
        let checks: Vec<_> = texts
            .iter()
            .map(|s| {
                let std = counter
                    .estimate_sampled(s, SampleOptions::default())
                    .unwrap();
                let equal = counter.estimate_sampled(s, matched).unwrap();
                [
                    counter.text_tokens(s).unwrap(),
                    std.tokens,
                    std.sampled_bytes,
                    u64::from(std.exact_fallback),
                    equal.tokens,
                    equal.sampled_bytes,
                    u64::from(equal.exact_fallback),
                    tiny.tokens(s),
                    fast.tokens(s),
                    light.tokens(s),
                    full.tokens(s),
                ]
            })
            .collect();
        let run = |k: usize, n| match names[k] {
            "bytes4" => time(&texts, n, |s| s.len().div_ceil(4) as u64),
            "chars4" => time(&texts, n, |s| s.chars().count().div_ceil(4) as u64),
            "tiny" => time(&texts, n, |s| tiny.tokens(s)),
            "fast" => time(&texts, n, |s| fast.tokens(s)),
            "balanced" => time(&texts, n, |s| light.tokens(s)),
            "full" => time(&texts, n, |s| full.tokens(s)),
            "regular" => time(&texts, n, |s| counter.text_tokens(s).unwrap()),
            "sampled" => time(&texts, n, |s| {
                counter
                    .estimate_sampled(s, SampleOptions::default())
                    .unwrap()
                    .tokens
            }),
            "sampled1024" => time(&texts, n, |s| {
                counter.estimate_sampled(s, matched).unwrap().tokens
            }),
            _ => unreachable!(),
        };
        let mut repeats = vec![1; names.len()];
        let mut times = vec![Vec::new(); names.len()];
        for (k, n) in repeats.iter_mut().enumerate() {
            while run(k, *n) < Duration::from_millis(3) {
                *n *= 2;
            }
            run(k, *n);
        }
        for trial in 0..11 {
            for i in 0..names.len() {
                let k = (i + trial) % names.len();
                let n = repeats[k];
                let elapsed = run(k, n).as_nanos() as f64 / (n * texts.len()) as f64;
                times[k].push(elapsed);
            }
        }
        let data: std::collections::BTreeMap<_, _> = names.iter().zip(&times).collect();
        println!("{}", serde_json::json!({"checks":checks,"times":data}));
    }
}
