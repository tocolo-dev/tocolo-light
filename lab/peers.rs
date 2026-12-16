//! Paired Rust APIs for Light and ZLogic's token-calibrator.
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::{Duration, Instant};
use tocolo_light::{Estimator, Mode};
use token_calibrator::TokenEstimator;

fn main() {
    let mut args = std::env::args().skip(1);
    let matrices = serde_json::from_slice(&std::fs::read(args.next().unwrap()).unwrap()).unwrap();
    let stock = TokenEstimator::new(None, Default::default());
    let trained = TokenEstimator::new(Some(matrices), Default::default());
    let model = "gpt-4o";
    assert!(trained.has(model));
    let light = Estimator::new(model).unwrap();
    let tiny = light.with_mode(Mode::Tiny);
    let fast = light.with_mode(Mode::Fast);
    let full = light.with_mode(Mode::Full);
    type Count<'a> = (&'static str, &'a dyn Fn(&str) -> u64);
    let ops: [Count<'_>; 8] = [
        ("bytes4", &|t| t.len().div_ceil(4) as u64),
        ("chars4", &|t| t.chars().count().div_ceil(4) as u64),
        ("tiny", &|t| tiny.tokens(t)),
        ("fast", &|t| fast.tokens(t)),
        ("balanced", &|t| light.tokens(t)),
        ("full", &|t| full.tokens(t)),
        ("stock", &|t| u64::from(stock.estimate(model, t))),
        ("fit", &|t| u64::from(trained.estimate(model, t))),
    ];
    for path in args {
        let texts: Vec<String> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let run = |f: &dyn Fn(&str) -> u64, n: usize| {
            let start = Instant::now();
            for _ in 0..n {
                for t in &texts {
                    black_box(f(black_box(t)));
                }
            }
            start.elapsed()
        };
        let mut counts = BTreeMap::new();
        let mut times = BTreeMap::new();
        let mut passes = BTreeMap::new();
        for (name, f) in ops {
            counts.insert(name, texts.iter().map(|s| f(s)).collect::<Vec<_>>());
            let mut n = 1;
            while run(f, n) < Duration::from_millis(3) {
                n *= 2;
            }
            run(f, n);
            passes.insert(name, n);
            times.insert(name, Vec::new());
        }
        for trial in 0..11 {
            for i in 0..ops.len() {
                let (name, f) = ops[(i + trial) % ops.len()];
                let n = passes[name];
                let ns = run(f, n).as_nanos() as f64 / (n * texts.len()) as f64;
                times.get_mut(name).unwrap().push(ns);
            }
        }
        println!("{}", serde_json::json!({"counts":counts,"times":times}));
    }
}
