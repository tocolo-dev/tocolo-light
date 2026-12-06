//! Repeatable local performance benchmark suite (zero external dependencies).
//! Run with: `cargo run --release --features parallel --example bench_suite`
use lexcount::{Counter, Options};
use std::time::{Duration, Instant};

fn bench<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> Duration {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        f();
        samples.push(start.elapsed());
    }
    samples.sort();
    samples[samples.len() / 2]
}

fn main() -> Result<(), lexcount::Error> {
    let gpt4o = Counter::new("gpt-4o", Options::default())?;
    let cl100k = Counter::new("text-embedding-3-small", Options::default())?;
    let claude = Counter::new("claude-opus-5-5", Options::default())?;

    let short =
        "The quick brown fox jumps over the lazy dog. Café 南山 🧪 fn main() { println!(\"ok\"); }";
    let doc_64k = short.repeat(750); // ~66 KB
    let doc_256k = short.repeat(3000); // ~265 KB
    let batch_1024: Vec<String> = (0..1024)
        .map(|i| format!("Document #{i}: {short}"))
        .collect();
    let sse_deltas: Vec<&str> = (0..200)
        .map(|i| if i % 5 == 0 { "token\n" } else { "delta " })
        .collect();

    println!("| Benchmark | Median | Notes |");
    println!("| --- | ---: | --- |");

    for (label, c) in [
        ("gpt-4o (o200k_base)", &gpt4o),
        ("text-embedding-3-small (cl100k_base)", &cl100k),
        ("claude-opus-5-5 (reconstructed DFA)", &claude),
    ] {
        let d_short = bench(20, 200, || {
            std::hint::black_box(c.text_tokens(short).unwrap());
        });
        let d_long = bench(5, 30, || {
            std::hint::black_box(c.text_tokens(&doc_64k).unwrap());
        });
        let mb_s = (doc_64k.len() as f64 / (1024.0 * 1024.0)) / d_long.as_secs_f64();
        println!(
            "| `{label}` — short ({} B) | {:.2} µs | {:.1} MiB/s on 66 KB ({:.2} ms) |",
            short.len(),
            d_short.as_secs_f64() * 1e6,
            mb_s,
            d_long.as_secs_f64() * 1e3
        );
    }

    let d_batch = bench(3, 15, || {
        std::hint::black_box(gpt4o.text_batch(&batch_1024).unwrap());
    });
    println!(
        "| `text_batch` (1,024 docs, parallel={}) | {:.2} ms | {:.0} docs/sec |",
        cfg!(feature = "parallel"),
        d_batch.as_secs_f64() * 1e3,
        1024.0 / d_batch.as_secs_f64()
    );

    let d_fits = bench(20, 200, || {
        std::hint::black_box(gpt4o.fits(&doc_256k, 1_000_000).unwrap());
    });
    println!(
        "| `fits()` O(1) short-circuit (265 KB, 1M budget) | {:.3} µs | skips tokenization |",
        d_fits.as_secs_f64() * 1e6
    );

    let d_trunc = bench(5, 50, || {
        std::hint::black_box(gpt4o.truncate(&doc_256k, 128).unwrap());
    });
    println!(
        "| `truncate()` incremental (265 KB → 128 tok) | {:.2} µs | avoids scanning tail |",
        d_trunc.as_secs_f64() * 1e6
    );

    let d_stream = bench(5, 50, || {
        let mut s = gpt4o.stream();
        for delta in &sse_deltas {
            std::hint::black_box(s.push(delta).unwrap());
        }
        std::hint::black_box(s.finish().unwrap());
    });
    let d_recount = bench(5, 50, || {
        let mut acc = String::new();
        for delta in &sse_deltas {
            acc.push_str(delta);
            std::hint::black_box(gpt4o.text_tokens(&acc).unwrap());
        }
    });
    println!(
        "| `StreamCounter` (200 SSE deltas) | {:.2} ms | {:.1}× faster than O(N²) recount ({:.2} ms) |",
        d_stream.as_secs_f64() * 1e3,
        d_recount.as_secs_f64() / d_stream.as_secs_f64(),
        d_recount.as_secs_f64() * 1e3
    );

    Ok(())
}
