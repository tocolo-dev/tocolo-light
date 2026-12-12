# Benchmark archive

These figures describe an earlier checkout. The comparison charts used Hugging Face `tokenizers` 0.22. The current optional Rust reference uses 0.23.2. The original commit and raw timing samples are unavailable here, so use the charts to understand the workloads. For a release decision, run both revisions on the same machine with the same assets and features.

The command below measures the current checkout. Set `LEXCOUNT_TEST_CACHE` to a [populated cache](examples.md#cli--offline-tokenizer-cache). For single-thread comparisons, omit `parallel` and set `TOKENIZERS_PARALLELISM=false`.

Measured on Apple M5 Max (18 cores), Rust `1.100`, release profile (`--features parallel,hf-tokenizers`), with medians in **decimal GB/s (10⁹ B/s)**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-vs-hf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-vs-hf-light.svg">
    <img alt="Lexcount Pure-Rust Exact vs Hugging Face tokenizers 0.22" src="assets/benchmarks-vs-hf-light.svg" width="860">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dual-path-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-dual-path-light.svg">
    <img alt="Lexcount full-input and sampling throughput" src="assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> The 16 MB inputs repeat prose and code. The 1 MiB Rust source benchmark below uses non-repeated text. Full-input timings include local estimators such as Claude. For sampling, throughput divides the entire input size by elapsed time, and error is relative to the full local count. The nominal 95% interval describes sampling uncertainty only. The Hugging Face comparison uses `encode_fast(text, false).len()` or `encode_batch_fast(..., false)` on matching tokenizers.
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```


## Full-input throughput (decimal GB/s)

| Model / Engine | 82 B Latency | 16 MB ASCII (1 core) | 16 MB ASCII (18 cores) | 16 MB Mixed Unicode (18 cores) |
| :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` (native `tokenizer.json` BPE) | 0.20 µs | 0.56 GB/s | **6.91 GB/s** | 4.21 GB/s |
| `Llama-3.3-70B` (native `tokenizer.json` BPE) | 0.19 µs | 0.52 GB/s | **6.68 GB/s** | 5.16 GB/s |
| `text-embedding-3-small` (`cl100k_base`, bundled BPE) | 0.17 µs | 0.57 GB/s | **6.55 GB/s** | 4.25 GB/s |
| `gpt-4o` (`o200k_base`, bundled BPE) | 0.21 µs | 0.47 GB/s | **5.99 GB/s** | 3.78 GB/s |
| `zai-org/GLM-5.3-Flash` (native `tokenizer.json` BPE) | 0.21 µs | 0.43 GB/s | **5.57 GB/s** | 4.35 GB/s |
| `mistral-large-2512` (native Tekken BPE) | 0.24 µs | 0.49 GB/s | **5.56 GB/s** | 3.43 GB/s |
| `DeepSeek-V4.1-Flash` (native 3-stage BPE) | 0.25 µs | 0.39 GB/s | **5.21 GB/s** | 1.78 GB/s |
| `claude-opus-5-5` (reconstructed DFA) | 0.62 µs | 0.47 GB/s | **4.96 GB/s** | 3.29 GB/s |
| `bge-large-en-v1.5` (native WordPiece) | 0.28 µs | 0.32 GB/s | **3.80 GB/s** | 1.15 GB/s |
| `gemma-4-12B-it` (native Metaspace BPE) | 0.22 µs | 0.20 GB/s | **2.58 GB/s** | 2.52 GB/s |
| `Amazon-FMR/Ergo` (native Metaspace BPE) | 0.38 µs | 0.18 GB/s | **2.38 GB/s** | 2.64 GB/s |
| `gemini-2.5-pro` (pure-Rust SentencePiece BPE) | 0.60 µs | 0.12 GB/s | **1.55 GB/s** | 1.72 GB/s |
| `bge-m3` (native Unigram Viterbi) | 0.43 µs | 0.06 GB/s | **0.82 GB/s** | 0.46 GB/s |

## Planning, Cold-Start, Non-Repeated Corpus & Streaming Operations

| Operation (Corpus · Layer · Concurrency) | Median (p95) | Notes |
| :--- | ---: | :--- |
| Cold `Counter::new` (bundled singletons, Rust) | 13.81 ms (`o200k`) · 5.17 ms (`cl100k`) · 0.03 ms (`claude`) | One-time process singleton init; subsequent opens reuse cached tables |
| `gpt-4o` non-repeated 1 MiB `src/**/*.rs` exact (Rust, 18c) | 0.78 ms (p95 1.03 ms) | 1.34 GB/s logical (249,764 tokens) |
| `gpt-4o` non-repeated 1 MiB `src/**/*.rs` `estimate_sampled` (Rust) | 0.61 ms (p95 0.91 ms) | 1.7 GB/s logical · 256 KB read · 0.51% error |
| `gpt-4o` non-repeated 1 MiB `src/**/*.rs` exact vs `estimate_sampled` (Python direct UTF-8 FFI) | 1.24 ms vs 1.16 ms (p95 1.34 / 1.39 ms) | Direct UTF-8 FFI avoids JSON copy (was 4.99 ms via JSON FFI); use `estimate_file_sampled` for multi-GB disk files |
| `text_batch` (1,024 docs, Rust, `rayon`) | 0.18–0.25 ms | ~4.0–5.5M docs/sec |
| `fits()` O(1) short-circuit (265 KB, Rust) | <0.001 µs | Skips tokenization via length bounds |
| `truncate()` incremental prefix hint (265 KB → 128 tok, Rust) | 4.88–5.38 µs | Zero full-document decode |
| `chunk_with()` (271 KB → 512-tok paragraphs, Rust) | 1.01–3.27 ms | Single-pass `token_spans` chunker |
| `trim_request()` (120 turns, 12.9k → 4.3k tok, Rust) | 0.34–0.40 ms | Estimate-seeded exact search, tool-pair safe |
| `StreamCounter::push()` (200 prose SSE deltas, Rust) | 0.08–0.09 ms | Amortized O(N) via seam flushes |
| `StreamCounter::feed()` 32 KB unbroken run (32 B deltas, Rust) | 3.59 ms (p95 4.07 ms) | **467× faster** than eager `push()` (1,675 ms) on seam-free runs |

## Stratified sampling and disk reads

| Model | Full input (16 MB) | `estimate_sampled` (16 MB RAM, 32 KB touched) | Actual Error (95% CI) | Real 5.09 MB Repo Corpus Error | 512 MB Heterogeneous Disk (`pread`, ~1 MB RAM) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `claude-opus-5-5` | 4.95 ms (3.30 GB/s) | **0.05 ms (305.5 GB/s)** | **0.01%** (±0.04%) | **0.21%** (±0.63%) | **1.73 ms (311.1 GB/s)** |
| `gpt-4o` | 4.17 ms (3.92 GB/s) | **0.11 ms (144.8 GB/s)** | **0.01%** (±0.05%) | **0.31%** (±0.70%) | **1.87 ms (289.2 GB/s)** |
| `Qwen/Qwen3.8-27B` | 3.87 ms (4.23 GB/s) | **0.20 ms (83.5 GB/s)** | **0.01%** (±0.05%) | **0.38%** (±0.81%) | **2.25 ms (240.1 GB/s)** |
| `google/gemma-4-12B-it` | 5.97 ms (2.74 GB/s) | **0.05 ms (336.9 GB/s)** | **0.02%** (±0.05%) | **0.38%** (±0.79%) | **3.58 ms (150.8 GB/s)** |
| `gemini-2.5-pro` | 9.47 ms (1.73 GB/s) | **0.12 ms (131.0 GB/s)** | **0.02%** (±0.05%) | **0.40%** (±0.79%) | **3.80 ms (141.9 GB/s)** |
| `BAAI/bge-m3` | 32.27 ms (0.51 GB/s) | **0.19 ms (85.3 GB/s)** | **0.03%** (±0.04%) | **0.47%** (±0.77%) | **3.37 ms (160.2 GB/s)** |
