//! Repeatable local performance benchmark suite (zero external dependencies).
//! Run with: `cargo run --release --features parallel --example bench_suite`
use std::time::{Duration, Instant};
use tocolo::{
    ChunkBoundary, ChunkOptions, ContentPart, Counter, Message, Options, Request, Role,
    TrimOptions, TrimStrategy,
};

fn bench_stats<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> (Duration, Duration) {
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
    let median = samples[samples.len() / 2];
    let p95_idx = ((samples.len() * 95) / 100).min(samples.len().saturating_sub(1));
    (median, samples[p95_idx])
}

fn bench<F: FnMut()>(warmup: usize, iters: usize, f: F) -> Duration {
    bench_stats(warmup, iters, f).0
}

fn load_rust_source_1mib() -> Option<String> {
    fn collect_rs(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_rs(&p, out);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
    let mut paths = Vec::new();
    collect_rs(std::path::Path::new("src"), &mut paths);
    paths.sort();
    let mut buf = String::with_capacity(1_048_576);
    for p in paths {
        if let Ok(s) = std::fs::read_to_string(&p) {
            if !buf.is_empty() {
                buf.push('\n');
            }
            buf.push_str(&s);
            if buf.len() >= 1_048_576 {
                break;
            }
        }
    }
    if buf.is_empty() {
        return None;
    }
    let cut = buf.floor_char_boundary(buf.len().min(1_048_576));
    buf.truncate(cut);
    Some(buf)
}

fn main() -> Result<(), tocolo::Error> {
    let t_cold_o200k = Instant::now();
    let gpt4o = Counter::new("gpt-4o", Options::default())?;
    let cold_o200k = t_cold_o200k.elapsed();

    let t_cold_cl100k = Instant::now();
    let cl100k = Counter::new("text-embedding-3-small", Options::default())?;
    let cold_cl100k = t_cold_cl100k.elapsed();

    let t_cold_claude = Instant::now();
    let claude = Counter::new("claude-opus-5-5", Options::default())?;
    let cold_claude = t_cold_claude.elapsed();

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
    println!(
        "| Cold `Counter::new` (bundled singletons) | {:.2} ms | `gpt-4o` {:.2} ms · `cl100k` {:.2} ms · `claude` {:.2} ms |",
        cold_o200k.as_secs_f64() * 1e3,
        cold_o200k.as_secs_f64() * 1e3,
        cold_cl100k.as_secs_f64() * 1e3,
        cold_claude.as_secs_f64() * 1e3,
    );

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
        let ascii_mb_s = (ascii_64k.len() as f64 / 1e6) / d_ascii.as_secs_f64();
        let mb_s = (doc_64k.len() as f64 / 1e6) / d_long.as_secs_f64();
        println!(
            "| `{label}` — ASCII ({} B) | {:.2} µs | {:.1} MB/s ASCII / {:.1} MB/s mixed Unicode (66 KB) |",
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
        "| `gpt-4o` single 1 MB doc (parallel={}) | {:.2} ms | {:.1} MB/s ({:.2} GB/s) intra-doc |",
        cfg!(feature = "parallel"),
        d_1m.as_secs_f64() * 1e3,
        (doc_1m.len() as f64 / 1e6) / d_1m.as_secs_f64(),
        (doc_1m.len() as f64 / 1e9) / d_1m.as_secs_f64()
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

    // Non-repeated 1 MiB Rust source corpus (`src/**/*.rs`) — median & p95, exact vs sampled.
    if let Some(src_1m) = load_rust_source_1mib() {
        let exact_tok = gpt4o.text_tokens(&src_1m)?;
        let (ex_med, ex_p95) = bench_stats(3, 20, || {
            std::hint::black_box(gpt4o.text_tokens(&src_1m).unwrap());
        });
        let samp = gpt4o.estimate_sampled(&src_1m, tocolo::SampleOptions::default())?;
        let (sa_med, sa_p95) = bench_stats(3, 20, || {
            std::hint::black_box(
                gpt4o
                    .estimate_sampled(&src_1m, tocolo::SampleOptions::default())
                    .unwrap(),
            );
        });
        let err_pct = (samp.tokens as f64 - exact_tok as f64).abs() / exact_tok as f64 * 100.0;
        println!(
            "| `gpt-4o` non-repeated 1 MiB `src/**/*.rs` exact (parallel={}) | {:.2} ms (p95 {:.2} ms) | {:.2} GB/s logical ({} tok, Rust direct) |",
            cfg!(feature = "parallel"),
            ex_med.as_secs_f64() * 1e3,
            ex_p95.as_secs_f64() * 1e3,
            (src_1m.len() as f64 / 1e9) / ex_med.as_secs_f64(),
            exact_tok,
        );
        println!(
            "| `gpt-4o` non-repeated 1 MiB `src/**/*.rs` `estimate_sampled` | {:.2} ms (p95 {:.2} ms) | {:.1} GB/s logical · {:.1} KB read · {:.2}% err (±{:.2}%) |",
            sa_med.as_secs_f64() * 1e3,
            sa_p95.as_secs_f64() * 1e3,
            (src_1m.len() as f64 / 1e9) / sa_med.as_secs_f64(),
            samp.sampled_bytes as f64 / 1024.0,
            err_pct,
            samp.relative_error_95 * 100.0,
        );
    }

    // Adversarial 32 KiB unbroken alphabetic run (32 B SSE deltas): eager `push` vs lazy `feed`.
    let unbroken_32k = "a".repeat(32_768);
    let (lazy_med, lazy_p95) = bench_stats(2, 15, || {
        let mut s = gpt4o.stream();
        for chunk in unbroken_32k.as_bytes().chunks(32) {
            s.feed(std::str::from_utf8(chunk).unwrap()).unwrap();
        }
        std::hint::black_box(s.finish().unwrap());
    });
    let (eager_med, eager_p95) = bench_stats(1, 3, || {
        let mut s = gpt4o.stream();
        for chunk in unbroken_32k.as_bytes().chunks(32) {
            std::hint::black_box(s.push(std::str::from_utf8(chunk).unwrap()).unwrap());
        }
        std::hint::black_box(s.finish().unwrap());
    });
    println!(
        "| `StreamCounter::feed()` 32 KB unbroken run (32 B deltas) | {:.2} ms (p95 {:.2} ms) | {:.0}× faster than eager `push()` ({:.1} ms, p95 {:.1} ms) |",
        lazy_med.as_secs_f64() * 1e3,
        lazy_p95.as_secs_f64() * 1e3,
        eager_med.as_secs_f64() / lazy_med.as_secs_f64(),
        eager_med.as_secs_f64() * 1e3,
        eager_p95.as_secs_f64() * 1e3,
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
        "| `chunk_with()` (271 KB → 512-tok paragraph chunks) | {:.2} ms | single-pass `token_spans` chunker |",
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
        "| `trim_request()` (120 turns, {full} → {} tok) | {:.2} ms | drop oldest turns |",
        full / 3,
        d_trim.as_secs_f64() * 1e3
    );

    // Reuse the counter and declarations, as in an agent counting its current history.
    let sonnet = Counter::new("claude-sonnet-5-5", Options::default())?;
    let mut history = Request {
        tools: (0..128)
            .map(|i| tocolo::ToolDefinition {
                name: format!("report_{i}"),
                description: Some("Read a report.".into()),
                parameters: Some(serde_json::json!({
                    "type":"object","properties":{"id":{"type":"string"}}
                })),
            })
            .collect(),
        ..Default::default()
    };
    for i in 0..96 {
        let id = Some(format!("call_{i}"));
        let call = tocolo::ToolCall {
            id: id.clone(),
            name: history.tools[(41 * i) % history.tools.len()].name.clone(),
            arguments: format!(r#"{{"id":"{i}"}}"#),
        };
        let mut reply = Message::text(Role::Tool, "Report received.");
        reply.tool_call_id = id;
        history.messages.extend([
            Message::text(Role::User, "Find the English and Korean reports."),
            Message {
                role: Role::Assistant,
                tool_calls: vec![call],
                ..Default::default()
            },
            reply,
        ]);
    }
    let mut half = history.clone();
    half.messages.drain(..history.messages.len() / 2);
    let options = TrimOptions {
        max_tokens: sonnet.count_request(&half)?.total,
        ..Default::default()
    };
    assert_eq!(sonnet.trim_request(&history, options)?.request, half);
    let count = bench(3, 30, || {
        std::hint::black_box(sonnet.count_request(&history).unwrap());
    });
    let trim = bench(3, 30, || {
        std::hint::black_box(sonnet.trim_request(&history, options).unwrap());
    });
    println!(
        "| `claude-sonnet-5-5` (128 tools, 96 calls) | {:.2} µs | warm count, {:.2} µs to trim half the history |",
        count.as_secs_f64() * 1e6,
        trim.as_secs_f64() * 1e6
    );

    let open_verified = |id: &str, opts: Options| -> Option<Counter> {
        let meta = tocolo::model(id)?;
        if meta.artifact.is_some() && opts.cache.is_none() {
            return None;
        }
        let Ok(c) = Counter::new(id, opts) else {
            return None;
        };
        if meta.artifact.is_some() && c.text_method().contains("missing_asset") {
            eprintln!("note: skipping `{id}` (pinned artifact missing from cache)");
            return None;
        }
        Some(c)
    };

    // Optional: cached open-weight and Gemini tokenizers (`TOCOLO_TEST_CACHE=<dir>`).
    if let Ok(cache) = std::env::var("TOCOLO_TEST_CACHE") {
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
            let Some(c) = open_verified(id, options) else {
                continue;
            };
            let d_ascii = bench(3, 20, || {
                std::hint::black_box(c.text_tokens(&ascii_64k).unwrap());
            });
            let d_mixed = bench(3, 20, || {
                std::hint::black_box(c.text_tokens(&doc_64k).unwrap());
            });
            let mb = |d: Duration| (ascii_64k.len() as f64 / 1e6) / d.as_secs_f64();
            println!(
                "| `{id}` ({}) | {:.2} ms | {:.1} MB/s ASCII / {:.1} MB/s mixed Unicode (66 KB) |",
                c.text_method().split(':').next().unwrap_or(""),
                d_mixed.as_secs_f64() * 1e3,
                mb(d_ascii),
                (doc_64k.len() as f64 / 1e6) / d_mixed.as_secs_f64()
            );
        }

        // Large-input (1 MB) throughput survey across every backend family (decimal MB/s & GB/s).
        println!(
            "\n### 1 MB Single-Document Throughput (parallel={}, decimal MB/s & GB/s)\n",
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
            "grok-4.7",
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
            let Some(c) = open_verified(id, options) else {
                continue;
            };
            let da = bench(2, 10, || {
                std::hint::black_box(c.text_tokens(&doc_1m).unwrap());
            });
            let dm = bench(2, 10, || {
                std::hint::black_box(c.text_tokens(&mixed_1m).unwrap());
            });
            let ra = (doc_1m.len() as f64 / 1e6) / da.as_secs_f64();
            let rm = (mixed_1m.len() as f64 / 1e6) / dm.as_secs_f64();
            println!(
                "| `{id}` | `{}` | {:.1} MB/s ({:.2} GB/s) | {:.1} MB/s ({:.2} GB/s) |",
                c.text_method().split(':').next().unwrap_or(""),
                ra,
                ra / 1000.0,
                rm,
                rm / 1000.0,
            );
        }
        let d_nonl = bench(2, 10, || {
            std::hint::black_box(gpt4o.text_tokens(&ascii_1m_no_nl).unwrap());
        });
        let r_nonl = (ascii_1m_no_nl.len() as f64 / 1e6) / d_nonl.as_secs_f64();
        println!(
            "\nNote: `gpt-4o` on 1 MB single-line ASCII (no newlines): {:.1} MB/s ({:.2} GB/s)",
            r_nonl,
            r_nonl / 1000.0
        );

        // Adaptive stratified sampling on a 16 MB mixed document.
        println!("\n### 16 MB mixed text (`estimate_sampled` vs full local count)\n");
        println!(
            "| Model | Full count | `estimate_sampled` | Absolute relative error (nominal 95% half-width) | Sample window bytes |"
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
            let Some(c) = open_verified(id, options) else {
                continue;
            };
            let exact_tok = c.text_tokens(&doc_16m).unwrap();
            let d_exact = bench(1, 5, || {
                std::hint::black_box(c.text_tokens(&doc_16m).unwrap());
            });
            let samp = c
                .estimate_sampled(&doc_16m, tocolo::SampleOptions::default())
                .unwrap();
            let d_samp = bench(2, 10, || {
                std::hint::black_box(
                    c.estimate_sampled(&doc_16m, tocolo::SampleOptions::default())
                        .unwrap(),
                );
            });
            let samp_err =
                (samp.tokens as f64 - exact_tok as f64).abs() / (exact_tok as f64) * 100.0;
            println!(
                "| `{id}` | {:.2} ms ({:.2} GB/s) | {:.2} ms (**{:.1} GB/s**) | {:.2}% (±{:.2}%) | {} KiB ({:.2}%) |",
                d_exact.as_secs_f64() * 1e3,
                gb_16m / d_exact.as_secs_f64(),
                d_samp.as_secs_f64() * 1e3,
                gb_16m / d_samp.as_secs_f64(),
                samp_err,
                samp.relative_error_95 * 100.0,
                samp.sampled_bytes / 1024,
                samp.sampled_bytes as f64 / doc_16m.len() as f64 * 100.0,
            );
        }

        // Optional apples-to-apples comparison against Hugging Face `tokenizers` (`encode_fast` / `encode_batch_fast`).
        // Run with: `TOCOLO_TEST_CACHE=/path/to/cache cargo run --release --features parallel,hf-tokenizers --example bench_suite`
        #[cfg(feature = "hf-tokenizers")]
        {
            println!(
                "\n### Tocolo Pure-Rust Exact vs. Hugging Face `tokenizers` 0.23 (`encode_fast`, parallel={})\n",
                cfg!(feature = "parallel")
            );
            println!(
                "| Model | 1 MB Single-Doc: Tocolo | 1 MB Single-Doc: HF `encode_fast` | Speedup | 1,024-Doc Batch: Tocolo | 1,024-Doc Batch: HF `encode_batch_fast` | Batch Speedup |"
            );
            println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
            let gb_mixed_1m = mixed_1m.len() as f64 / 1e9;
            let batch_mixed: Vec<String> =
                (0..1024).map(|i| format!("Doc #{i}: {short}")).collect();
            let batch_refs: Vec<&str> = batch_mixed.iter().map(String::as_str).collect();
            let gb_batch: f64 = batch_mixed.iter().map(|s| s.len() as f64).sum::<f64>() / 1e9;
            for id in [
                "Qwen/Qwen3.8-27B",
                "meta-llama/Llama-3.3-70B-Instruct",
                "deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "google/gemma-4-12B-it",
                "BAAI/bge-large-en-v1.5",
                "BAAI/bge-m3",
            ] {
                let (Some(c), Some(meta)) = (open_verified(id, options), tocolo::model(id)) else {
                    continue;
                };
                let Some(art_name) = meta.artifact.as_deref() else {
                    continue;
                };
                let Some(art) = tocolo::artifact(art_name) else {
                    continue;
                };
                let art_path = std::path::Path::new(&cache).join(&art.sha256);
                let Ok(raw) = std::fs::read(&art_path) else {
                    continue;
                };
                let Ok(mut hf) = tokenizers::Tokenizer::from_bytes(&raw) else {
                    continue;
                };
                hf.with_padding(None);
                let _ = hf.with_truncation(None);

                // Verify 100% exact count parity before timing.
                let lc_tok = c.text_tokens(&mixed_1m).unwrap();
                let hf_tok = hf.encode_fast(mixed_1m.as_str(), false).unwrap().len() as u64;
                assert_eq!(lc_tok, hf_tok, "count mismatch vs HF tokenizers for {id}");
                let lc_batch = c.text_batch(&batch_refs).unwrap();
                let hf_batch: Vec<u64> = hf
                    .encode_batch_fast(batch_refs.clone(), false)
                    .unwrap()
                    .into_iter()
                    .map(|e| e.len() as u64)
                    .collect();
                assert_eq!(
                    lc_batch, hf_batch,
                    "batch mismatch vs HF tokenizers for {id}"
                );

                let d_lc = bench(2, 10, || {
                    std::hint::black_box(c.text_tokens(&mixed_1m).unwrap());
                });
                let d_hf = bench(1, 5, || {
                    std::hint::black_box(hf.encode_fast(mixed_1m.as_str(), false).unwrap().len());
                });
                let d_lc_b = bench(2, 15, || {
                    std::hint::black_box(c.text_batch(&batch_refs).unwrap());
                });
                let d_hf_b = bench(1, 10, || {
                    std::hint::black_box(hf.encode_batch_fast(batch_refs.clone(), false).unwrap());
                });
                let lc_gbs = gb_mixed_1m / d_lc.as_secs_f64();
                let hf_gbs = gb_mixed_1m / d_hf.as_secs_f64();
                let lc_b_gbs = gb_batch / d_lc_b.as_secs_f64();
                let hf_b_gbs = gb_batch / d_hf_b.as_secs_f64();
                println!(
                    "| `{id}` | {:.2} GB/s ({:.2} ms) | {:.3} GB/s ({:.2} ms) | {:.1}× | {:.2} GB/s ({:.2} ms) | {:.3} GB/s ({:.2} ms) | {:.1}× |",
                    lc_gbs,
                    d_lc.as_secs_f64() * 1e3,
                    hf_gbs,
                    d_hf.as_secs_f64() * 1e3,
                    d_hf.as_secs_f64() / d_lc.as_secs_f64(),
                    lc_b_gbs,
                    d_lc_b.as_secs_f64() * 1e3,
                    hf_b_gbs,
                    d_hf_b.as_secs_f64() * 1e3,
                    d_hf_b.as_secs_f64() / d_lc_b.as_secs_f64(),
                );
            }
        }
    }

    // Optional extended suite (`TOCOLO_BENCH_EXTENDED=1|true|yes`):
    // Runs bundled models unconditionally, and includes pinned open-weight checkpoints when
    // `TOCOLO_TEST_CACHE` is also set.
    let run_extended = std::env::var("TOCOLO_BENCH_EXTENDED")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    if run_extended {
        let ext_cache = std::env::var("TOCOLO_TEST_CACHE").ok();
        let ext_options = Options {
            cache: ext_cache.as_deref().map(std::path::Path::new),
            exact_text: false,
        };
        if ext_cache.is_none() {
            println!(
                "\nNote: `TOCOLO_TEST_CACHE` not set; running extended suite on bundled models only (set `TOCOLO_TEST_CACHE=/path/to/cache` to include pinned open-weight checkpoints)."
            );
        }
        let mixed_1m = format!("{short}\n").repeat(11_000);
        let doc_16m = mixed_1m.repeat(16);
        let gb_16m = doc_16m.len() as f64 / 1e9;
        let open_ext = |id: &str| -> Option<Counter> { open_verified(id, ext_options) };

        println!(
            "\n### 16 MB Exact Throughput Survey (parallel={}, decimal GB/s)\n",
            cfg!(feature = "parallel")
        );
        println!("| Model | 16 MB ASCII (GB/s) | 16 MB Mixed Unicode (GB/s) |");
        println!("| --- | ---: | ---: |");
        let ascii_16m = doc_1m.repeat(16);
        let gb_ascii_16m = ascii_16m.len() as f64 / 1e9;
        for id in [
            "Qwen/Qwen3.8-27B",
            "meta-llama/Llama-3.3-70B-Instruct",
            "gpt-4o",
            "text-embedding-3-small",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "zai-org/GLM-5.3-Flash",
            "mistral-large-2512",
            "BAAI/bge-large-en-v1.5",
            "claude-opus-5-5",
            "google/gemma-4-12B-it",
            "Amazon-FMR/Ergo",
            "gemini-2.5-pro",
            "BAAI/bge-m3",
        ] {
            let Some(c) = open_ext(id) else {
                continue;
            };
            let da = bench(1, 5, || {
                std::hint::black_box(c.text_tokens(&ascii_16m).unwrap());
            });
            let dm = bench(1, 5, || {
                std::hint::black_box(c.text_tokens(&doc_16m).unwrap());
            });
            println!(
                "| `{id}` | {:.2} GB/s ({:.2} ms) | {:.2} GB/s ({:.2} ms) |",
                gb_ascii_16m / da.as_secs_f64(),
                da.as_secs_f64() * 1e3,
                gb_16m / dm.as_secs_f64(),
                dm.as_secs_f64() * 1e3,
            );
        }

        // Build a genuinely non-repeated heterogeneous corpus from local repo text files.
        let mut repo_corpus = String::new();
        fn collect_text(dir: &std::path::Path, out: &mut String) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for path in paths {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if matches!(name, ".git" | "target" | "dist" | "node_modules" | "pkg") {
                    continue;
                }
                if path.is_dir() {
                    collect_text(&path, out);
                } else if matches!(
                    path.extension().and_then(|e| e.to_str()),
                    Some(
                        "rs" | "md"
                            | "py"
                            | "js"
                            | "ts"
                            | "json"
                            | "toml"
                            | "txt"
                            | "h"
                            | "hpp"
                            | "go"
                            | "rb"
                            | "swift"
                            | "html"
                            | "css"
                    )
                ) && let Ok(text) = std::fs::read_to_string(&path)
                {
                    out.push_str(&text);
                    out.push('\n');
                }
            }
        }
        collect_text(std::path::Path::new("."), &mut repo_corpus);
        if repo_corpus.len() > 100_000 {
            let repo_gb = repo_corpus.len() as f64 / 1e9;
            println!(
                "\n### Real Non-Repeated Repository Corpus ({:.2} MB, parallel={})\n",
                repo_corpus.len() as f64 / 1e6,
                cfg!(feature = "parallel")
            );
            println!(
                "| Model | Full count | `estimate_sampled` | Absolute relative error (nominal 95% half-width) | Sample window bytes |"
            );
            println!("| --- | ---: | ---: | ---: | ---: |");
            for id in [
                "gpt-4o",
                "Qwen/Qwen3.8-27B",
                "claude-opus-5-5",
                "google/gemma-4-12B-it",
                "gemini-2.5-pro",
                "BAAI/bge-m3",
            ] {
                let Some(c) = open_ext(id) else {
                    continue;
                };
                let exact_tok = c.text_tokens(&repo_corpus).unwrap();
                let d_ex = bench(1, 5, || {
                    std::hint::black_box(c.text_tokens(&repo_corpus).unwrap());
                });
                let samp = c
                    .estimate_sampled(&repo_corpus, tocolo::SampleOptions::default())
                    .unwrap();
                let d_sa = bench(2, 10, || {
                    std::hint::black_box(
                        c.estimate_sampled(&repo_corpus, tocolo::SampleOptions::default())
                            .unwrap(),
                    );
                });
                let err = (samp.tokens as f64 - exact_tok as f64).abs() / exact_tok as f64 * 100.0;
                println!(
                    "| `{id}` | {:.2} ms ({:.2} GB/s, {} tok) | {:.2} ms ({:.1} GB/s) | {:.2}% (±{:.2}%) | {} KiB ({:.2}%) |",
                    d_ex.as_secs_f64() * 1e3,
                    repo_gb / d_ex.as_secs_f64(),
                    exact_tok,
                    d_sa.as_secs_f64() * 1e3,
                    repo_gb / d_sa.as_secs_f64(),
                    err,
                    samp.relative_error_95 * 100.0,
                    samp.sampled_bytes / 1024,
                    samp.sampled_bytes as f64 / repo_corpus.len() as f64 * 100.0,
                );
            }
        }

        // Sample a file of at least 512 MiB.
        // Uses `NamedTempFile` so concurrent runs never clobber and panics/Ctrl-C auto-clean.
        let disk_seed = if repo_corpus.len() > 100_000 {
            repo_corpus.as_bytes()
        } else {
            doc_16m.as_bytes()
        };
        let mut tmp_file = tempfile::NamedTempFile::new()?;
        {
            use std::io::Write;
            let mut written = 0usize;
            while written < 512 * 1024 * 1024 {
                tmp_file.write_all(disk_seed)?;
                written += disk_seed.len();
            }
            tmp_file.flush()?;
        }
        let tmp_path = tmp_file.path();
        let file_bytes = std::fs::metadata(tmp_path)?.len();
        let file_gb = file_bytes as f64 / 1e9;
        println!("\n### Disk file of at least 512 MiB (`estimate_file_sampled`)\n");
        println!(
            "| Model | Latency | Logical throughput | Nominal 95% half-width | Sample window bytes |"
        );
        println!("| --- | ---: | ---: | ---: | ---: |");
        for id in [
            "gpt-4o",
            "Qwen/Qwen3.8-27B",
            "claude-opus-5-5",
            "google/gemma-4-12B-it",
            "gemini-2.5-pro",
            "BAAI/bge-m3",
        ] {
            let Some(c) = open_ext(id) else {
                continue;
            };
            let samp = c
                .estimate_file_sampled(tmp_path, tocolo::SampleOptions::default())
                .unwrap();
            let d_file = bench(2, 10, || {
                std::hint::black_box(
                    c.estimate_file_sampled(tmp_path, tocolo::SampleOptions::default())
                        .unwrap(),
                );
            });
            println!(
                "| `{id}` | {:.2} ms | {:.1} GB/s | ±{:.2}% | {} KiB |",
                d_file.as_secs_f64() * 1e3,
                file_gb / d_file.as_secs_f64(),
                samp.relative_error_95 * 100.0,
                samp.sampled_bytes / 1024,
            );
        }
    }

    Ok(())
}
