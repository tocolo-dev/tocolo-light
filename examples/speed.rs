//! Run with cargo run --release --locked --example speed
mod bench_input;
use bench_input::{bench, inputs};
use tocolo_light::{Estimator, Mode};

fn main() {
    let counter = Estimator::new("gpt-4o").unwrap();
    println!("kind\tbytes\tmethod\tmedian_ns\tp90_ns");
    for (kind, docs) in inputs() {
        bench(kind, "bytes/4", &docs, |s| s.len().div_ceil(4) as u64);
        bench(kind, "chars/4", &docs, |s| {
            s.chars().count().div_ceil(4) as u64
        });
        for mode in [
            Mode::Tiny,
            Mode::Fast,
            Mode::Selective,
            Mode::Balanced,
            Mode::Full,
        ] {
            let est = counter.with_mode(mode);
            bench(kind, mode.name(), &docs, |s| est.tokens(s));
        }
    }
}
