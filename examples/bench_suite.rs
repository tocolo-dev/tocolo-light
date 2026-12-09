//! Repeatable local performance benchmark suite (zero external dependencies).
//! Run with: `cargo run --release --features parallel --example bench_suite`
use lexcount::{
    ChunkBoundary, ChunkOptions, ContentPart, Counter, Message, Options, Request, Role,
    TrimOptions, TrimStrategy,
};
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
    let ascii_short =
        "The quick brown fox jumps over the lazy dog. fn main() { println!(\"ok\"); } // 2026";
    let ascii_64k = ascii_short.repeat(800); // ~66 KB pure ASCII prose/code
    let doc_64k = short.repeat(750); // ~66 KB mixed Unicode
    let doc_256k = short.repeat(3000); // ~265 KB
    let batch_1024: Vec<String> = (0..1024)
        .map(|i| format!("Document #{i}: {ascii_short}"))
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
            std::hint::black_box(c.text_tokens(ascii_short).unwrap());
        });
        let d_ascii = bench(5, 30, || {
            std::hint::black_box(c.text_tokens(&ascii_64k).unwrap());
        });
        let d_long = bench(5, 30, || {
            std::hint::black_box(c.text_tokens(&doc_64k).unwrap());
        });
        let ascii_mb_s = (ascii_64k.len() as f64 / (1024.0 * 1024.0)) / d_ascii.as_secs_f64();
        let mb_s = (doc_64k.len() as f64 / (1024.0 * 1024.0)) / d_long.as_secs_f64();
        println!(
            "| `{label}` — ASCII ({} B) | {:.2} µs | {:.1} MiB/s ASCII / {:.1} MiB/s mixed Unicode (66 KB) |",
            ascii_short.len(),
            d_short.as_secs_f64() * 1e6,
            ascii_mb_s,
            mb_s
        );
    }

    let doc_1m = format!("{ascii_short}\n").repeat(12_500); // ~1.04 MB
    let d_1m = bench(3, 15, || {
        std::hint::black_box(gpt4o.text_tokens(&doc_1m).unwrap());
    });
    println!(
        "| `gpt-4o` single 1 MB doc (parallel={}) | {:.2} ms | {:.1} MiB/s intra-doc |",
        cfg!(feature = "parallel"),
        d_1m.as_secs_f64() * 1e3,
        (doc_1m.len() as f64 / (1024.0 * 1024.0)) / d_1m.as_secs_f64()
    );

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

    let paragraphs = format!("{short}\n\n").repeat(3000);
    let d_chunk = bench(3, 20, || {
        std::hint::black_box(
            gpt4o
                .chunk_with(
                    &paragraphs,
                    ChunkOptions {
                        max_tokens: 512,
                        overlap_tokens: 0,
                        boundary: ChunkBoundary::Paragraph,
                    },
                )
                .unwrap(),
        );
    });
    println!(
        "| `chunk_with()` (271 KB → 512-tok paragraph chunks) | {:.2} ms | interpolated prefix search |",
        d_chunk.as_secs_f64() * 1e3
    );

    let conversation = Request {
        system: Some(vec![ContentPart::Text {
            text: "You are a helpful assistant.".into(),
        }]),
        messages: (0..120)
            .map(|i| {
                let role = if i % 2 == 0 {
                    Role::User
                } else {
                    Role::Assistant
                };
                Message::text(role, format!("Turn {i}: {}", short.repeat(1 + i % 7)))
            })
            .collect(),
        tools: Vec::new(),
        response_format: None,
    };
    let full = gpt4o.count_request(&conversation)?.total;
    let d_trim = bench(3, 30, || {
        std::hint::black_box(
            gpt4o
                .trim_request(
                    &conversation,
                    TrimOptions {
                        max_tokens: full / 3,
                        reserved_output: 0,
                        strategy: TrimStrategy::DropOldest,
                        preserve_tool_pairs: true,
                        truncate_last: false,
                    },
                )
                .unwrap(),
        );
    });
    println!(
        "| `trim_request()` (120 turns, {full} → {} tok) | {:.2} ms | estimate-seeded exact search |",
        full / 3,
        d_trim.as_secs_f64() * 1e3
    );

    // Optional: cached open-weight and Gemini tokenizers (`LEXCOUNT_TEST_CACHE=<dir>`).
    if let Ok(cache) = std::env::var("LEXCOUNT_TEST_CACHE") {
        let options = Options {
            cache: Some(std::path::Path::new(&cache)),
            exact_text: false,
        };
        for id in [
            "mistral-large-2512",
            "mistral-large-4",
            "kimi-k2.6",
            "qwen-max",
            "Qwen/Qwen3-0.6B",
            "meta-llama/Llama-3.3-70B-Instruct",
            "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
            "deepseek-ai/DeepSeek-V3.2",
            "glm-4.5",
            "google/gemma-4-12B-it",
            "Amazon-FMR/Ergo",
            "BAAI/bge-large-en-v1.5",
            "BAAI/bge-m3",
            "tinker/thinkingmachines/Inkling-2-Mini",
            "gemini-2.0-flash",
            "gemini-4-neon",
        ] {
            let Ok(c) = Counter::new(id, options) else {
                continue;
            };
            let d_ascii = bench(3, 20, || {
                std::hint::black_box(c.text_tokens(&ascii_64k).unwrap());
            });
            let d_mixed = bench(3, 20, || {
                std::hint::black_box(c.text_tokens(&doc_64k).unwrap());
            });
            let mib = |d: Duration| (ascii_64k.len() as f64 / (1024.0 * 1024.0)) / d.as_secs_f64();
            println!(
                "| `{id}` ({}) | {:.2} ms | {:.1} MiB/s ASCII / {:.1} MiB/s mixed Unicode (66 KB) |",
                c.text_method().split(':').next().unwrap_or(""),
                d_mixed.as_secs_f64() * 1e3,
                mib(d_ascii),
                (doc_64k.len() as f64 / (1024.0 * 1024.0)) / d_mixed.as_secs_f64()
            );
        }

        // Large-input (1 MB) throughput survey across every backend family.
        println!(
            "\n### 1 MB Single-Document Throughput (parallel={})\n",
            cfg!(feature = "parallel")
        );
        println!("| Model | Engine | 1 MB ASCII | 1 MB Mixed Unicode |");
        println!("| --- | --- | ---: | ---: |");
        let mixed_1m = format!("{short}\n").repeat(11_000); // ~1.0 MB mixed Unicode with newlines
        let ascii_1m_no_nl = ascii_short.repeat(12_500); // ~1.04 MB single-line ASCII (no newlines)
        for id in [
            "gpt-4o",
            "text-embedding-3-small",
            "claude-opus-5-5",
            "grok-4",
            "mistral-large-2512",
            "kimi-k2.6",
            "Qwen/Qwen3.8-27B",
            "LiquidAI/LFM3-1.7B",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "zai-org/GLM-5.3-Flash",
            "google/gemma-4-12B-it",
            "Amazon-FMR/Ergo",
            "gemini-2.5-pro",
            "gemini-4-neon",
            "BAAI/bge-large-en-v1.5",
            "BAAI/bge-m3",
            "tinker/thinkingmachines/Inkling-2-Mini",
        ] {
            let Ok(c) = Counter::new(id, options) else {
                continue;
            };
            let da = bench(2, 10, || {
                std::hint::black_box(c.text_tokens(&doc_1m).unwrap());
            });
            let dm = bench(2, 10, || {
                std::hint::black_box(c.text_tokens(&mixed_1m).unwrap());
            });
            let ra = (doc_1m.len() as f64 / (1024.0 * 1024.0)) / da.as_secs_f64();
            let rm = (mixed_1m.len() as f64 / (1024.0 * 1024.0)) / dm.as_secs_f64();
            println!(
                "| `{id}` | `{}` | {:.1} MiB/s ({:.2} GiB/s) | {:.1} MiB/s ({:.2} GiB/s) |",
                c.text_method().split(':').next().unwrap_or(""),
                ra,
                ra / 1024.0,
                rm,
                rm / 1024.0,
            );
        }
        let d_nonl = bench(2, 10, || {
            std::hint::black_box(gpt4o.text_tokens(&ascii_1m_no_nl).unwrap());
        });
        let r_nonl = (ascii_1m_no_nl.len() as f64 / (1024.0 * 1024.0)) / d_nonl.as_secs_f64();
        println!(
            "\nNote: `gpt-4o` on 1 MB single-line ASCII (no newlines): {:.1} MiB/s ({:.2} GiB/s)",
            r_nonl,
            r_nonl / 1024.0
        );

        // High-bandwidth, low-energy estimation paths on a 16 MB mixed document.
        println!(
            "\n### 16 MB High-Bandwidth / Low-Energy Estimation (`estimate_sampled` vs `estimate_fast` vs exact)\n"
        );
        println!(
            "| Model | Exact (16 MB) | `estimate_sampled` (<1% CI) | Sampled Error / Bytes | `estimate_fast` (1-core) |"
        );
        println!("| --- | ---: | ---: | ---: | ---: |");
        let doc_16m = mixed_1m.repeat(16);
        let gb_16m = doc_16m.len() as f64 / 1e9;
        for id in [
            "gpt-4o",
            "Qwen/Qwen3.8-27B",
            "google/gemma-4-12B-it",
            "claude-opus-5-5",
            "gemini-2.5-pro",
            "BAAI/bge-m3",
        ] {
            let Ok(c) = Counter::new(id, options) else {
                continue;
            };
            let exact_tok = c.text_tokens(&doc_16m).unwrap();
            let d_exact = bench(1, 5, || {
                std::hint::black_box(c.text_tokens(&doc_16m).unwrap());
            });
            let samp = c
                .estimate_sampled(&doc_16m, lexcount::SampleOptions::default())
                .unwrap();
            let d_samp = bench(2, 10, || {
                std::hint::black_box(
                    c.estimate_sampled(&doc_16m, lexcount::SampleOptions::default())
                        .unwrap(),
                );
            });
            let fast_tok = c.estimate_fast_tokens(&doc_16m);
            let d_fast = bench(2, 10, || {
                std::hint::black_box(c.estimate_fast_tokens(&doc_16m));
            });
            let samp_err =
                (samp.tokens as f64 - exact_tok as f64).abs() / (exact_tok as f64) * 100.0;
            let fast_err = (fast_tok as f64 - exact_tok as f64).abs() / (exact_tok as f64) * 100.0;
            println!(
                "| `{id}` | {:.2} ms ({:.2} GB/s) | {:.2} ms (**{:.1} GB/s**) | {:.2}% ({} KB) | {:.2} ms ({:.2} GB/s, {:.2}% err) |",
                d_exact.as_secs_f64() * 1e3,
                gb_16m / d_exact.as_secs_f64(),
                d_samp.as_secs_f64() * 1e3,
                gb_16m / d_samp.as_secs_f64(),
                samp_err,
                samp.sampled_bytes / 1024,
                d_fast.as_secs_f64() * 1e3,
                gb_16m / d_fast.as_secs_f64(),
                fast_err,
            );
        }
    }

    Ok(())
}
