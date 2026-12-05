//! Reproducible single-thread warm and cold measurements on mixed UTF-8 input.
use lexcount::{Counter, Options};
use std::{hint::black_box, path::Path, time::Instant};
fn main() -> Result<(), lexcount::Error> {
    let args: Vec<_> = std::env::args().collect();
    let model = args.get(1).map(String::as_str).unwrap_or("gpt-4o");
    let start = Instant::now();
    let c = Counter::new(
        model,
        Options {
            cache: args.get(2).map(Path::new),
            exact_text: false,
        },
    )?;
    let sample = "Summarize the results for café 南山.\nfn cost(n: u64) -> u64 { n * 3 }\n";
    let first = c.text(sample)?;
    println!(
        "model={model} method={} prepare+first={:.1}ms",
        first.method,
        start.elapsed().as_secs_f64() * 1000.
    );
    for (repetitions, iterations) in [(1, 5000), (1024, 100)] {
        let text = sample.repeat(repetitions);
        let t = Instant::now();
        for _ in 0..iterations {
            black_box(c.text(black_box(&text))?);
        }
        let seconds = t.elapsed().as_secs_f64();
        println!(
            "{} bytes: {:.2} µs/call, {:.2} MiB/s",
            text.len(),
            seconds * 1e6 / iterations as f64,
            text.len() as f64 * iterations as f64 / seconds / 1048576.
        );
    }
    Ok(())
}
