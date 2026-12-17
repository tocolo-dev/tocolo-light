//! In-process wall timer. A separate parent reads the CPU counters while
//! this process is blocked on stdin. Input parsing and model setup happen once.
#![forbid(unsafe_code)]
use std::hint::black_box;
use std::io::{self, BufRead, Write};
use std::time::Instant;
use tocolo::{Counter, Options, SampleOptions};
use tocolo_light::{Estimator, v2};

type Operation<'a> = (&'static str, &'a dyn Fn(&str) -> u64);

fn batch(texts: &[String], op: &dyn Fn(&str) -> u64, reps: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..reps {
        for text in texts {
            black_box(op(black_box(text.as_str())));
        }
    }
    start.elapsed().as_nanos()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let model = args.next().unwrap();
    let regular = Counter::new(
        &model,
        Options {
            cache: None,
            exact_text: true,
        },
    )
    .unwrap();
    assert_eq!(regular.text_quality().to_string(), "exact");
    let v1 = Estimator::new(&model).unwrap();
    let balanced = v2::Estimator::from_family(v1.family());
    let tiny = balanced.with_mode(v2::Mode::Tiny);
    let fast = balanced.with_mode(v2::Mode::Fast);
    let full = balanced.with_mode(v2::Mode::Full);
    let mut texts = Vec::new();
    for file in args {
        texts.extend(serde_json::from_slice::<Vec<String>>(&std::fs::read(file).unwrap()).unwrap());
    }
    assert!(!texts.is_empty());
    let ops: &[Operation] = &[
        ("floor", &|_| 0),
        ("bytes4", &|s| s.len().div_ceil(4) as u64),
        ("chars4", &|s| s.chars().count().div_ceil(4) as u64),
        ("v1", &|s| v1.tokens(s)),
        ("tiny", &|s| tiny.tokens(s)),
        ("fast", &|s| fast.tokens(s)),
        ("balanced", &|s| balanced.tokens(s)),
        ("full", &|s| full.tokens(s)),
        ("dense512", &|s| balanced.capped(s, 512)),
        ("dense1024", &|s| balanced.capped(s, 1024)),
        ("dense2048", &|s| balanced.capped(s, 2048)),
        ("wide", &|s| fast.capped(s, 4096)),
        ("switch512", &|s| {
            if s.len() <= 512 { balanced } else { fast }.tokens(s)
        }),
        ("switch256", &|s| {
            if s.len() <= 256 { balanced } else { fast }.tokens(s)
        }),
        ("middle", &|s| {
            if s.len() <= 512 {
                balanced.tokens(s)
            } else {
                fast.capped(s, if s.len() >= 32768 { 8192 } else { 4096 })
            }
        }),
        ("regular", &|s| regular.text_tokens(s).unwrap()),
        ("sampled", &|s| {
            regular
                .estimate_sampled(s, SampleOptions::default())
                .unwrap()
                .tokens
        }),
    ];
    println!("{}", texts.len());
    io::stdout().flush().unwrap();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let (name, n) = line.split_once(' ').unwrap();
        let reps = n.parse().unwrap();
        if name == "verify" {
            for text in &texts {
                assert_eq!(fast.capped(text, 512), tiny.tokens(text));
                assert_eq!(fast.capped(text, 2048), fast.tokens(text));
                let cap = v2::Mode::Balanced.payload(text.len()).max(4096);
                assert_eq!(balanced.capped(text, cap), balanced.tokens(text));
            }
            println!("true");
        } else {
            let op = ops.iter().find(|op| op.0 == name).unwrap().1;
            if reps == 0 {
                let counts = texts.iter().map(|s| op(s)).collect::<Vec<u64>>();
                println!("{}", serde_json::to_string(&counts).unwrap());
            } else {
                println!("{}", batch(&texts, op, reps));
            }
        }
        io::stdout().flush().unwrap();
    }
}
