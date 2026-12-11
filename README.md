# Lexcount

**English** · [中文](docs/i18n/README.zh-CN.md) · [日本語](docs/i18n/README.ja.md) · [Español](docs/i18n/README.es.md) · [Français](docs/i18n/README.fr.md) · [한국어](docs/i18n/README.ko.md)

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Pure Rust · Zero CMake](https://img.shields.io/badge/build-pure%20Rust%20%C2%B7%200%20CMake-orange.svg)
![MSRV: 1.91+](https://img.shields.io/badge/MSRV-1.91%2B-informational.svg)
![Catalog: 455 Models · 185 Artifacts](https://img.shields.io/badge/catalog-455%20models%20%C2%B7%20185%20artifacts-2ea44f.svg)
![Targets: 10 Targets · Native + WASM + CLI](https://img.shields.io/badge/targets-10%20targets%20%C2%B7%20native%20%2B%20WASM%20%2B%20CLI-8250df.svg)
![Network: Zero on Counting Path](https://img.shields.io/badge/runtime%20network-0%20calls-0e8a6d.svg)

**Lexcount** is an MIT-licensed, pure-Rust library for **offline, model-aware token counting, exact UTF-8 byte-span extraction, structured API request budgeting, prompt profiling, multimodal sizing, and cost estimation** across **455 open-weight and closed models**. Rust, Python, Node.js, TypeScript, C, C++17, Swift, Ruby, Go, and WebAssembly share the exact same compiled counting core—making **zero network calls** on the counting path and requiring no API keys, CMake, C++ toolchains, or model weights.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg">
    <img alt="Lexcount Dual-Path Architecture" src="docs/assets/architecture-light.svg" width="860">
  </picture>
</p>

> **Quick Navigation**: [Model Catalog](docs/models.md) · [Accuracy & Coverage](docs/coverage.md) · [Feature Guide](docs/application.md) · [Architecture](docs/architecture.md) · [For AI Agents (`llms.txt`)](llms.txt) · [Contributor & Agent Guide (`AGENTS.md`)](AGENTS.md)

## Why Lexcount? (And How It Differs from Tokenizers)

Most tokenizer libraries (`tiktoken`, Hugging Face `tokenizers`, `gigatoken`) are built to **encode text into `Vec<u32>` token IDs for model inference or training**—which leaves application developers to stitch together separate libraries for closed models (Claude, Gemini, Grok), chat/tool framing, images/audio/PDFs, context-window checks, and billing math.

Lexcount is purpose-built for the **pre-flight counting, budgeting, and cost-analysis layer**, and exposes **two complementary counting paths** in one zero-network core:

- **Path 1 — Exact & Model-Aware Core (`0.8–6.9 GB/s`)**: For prompts, API requests, chat turns, RAG chunking, exact UTF-8 `token_spans`, streaming SSE deltas, and billing reconciliation. Skips `Vec<u32>` ID allocation and runs 16 pure-Rust tokenizer families with explicit `quality` (`exact`, `formula`, or `estimate`).
- **Path 2 — `<1%` Stratified Sampling Core (`83–337 GB/s` RAM · `142–311 GB/s` Disk)**: For multi-megabyte documents, codebases, and multi-GB files on disk (`pread` / `seek_read` in ~1 MB RAM). Uses jittered binary-tree sampling + a 32-byte context halo to return calibrated 95% confidence bounds. For hard admission gates, `check_context_sampled` short-circuits only on mathematically proven bounds and escalates to Path 1 otherwise (carrying `provisional: true` for estimated models); callers accepting statistical risk can opt into `check_context_sampled_provisional` / `--provisional-budget`.

| Capability | **Lexcount** | `tiktoken` | HF `tokenizers` | `gigatoken` |
| :--- | :---: | :---: | :---: | :---: |
| **Primary focus** | Counting, spans, budgeting & pricing | OpenAI ID encoding | General ID encoding | High-speed BPE encoding |
| **Closed + open models** (OpenAI, Claude, Gemini, Grok, Qwen, Llama, Mistral, Gemma, DeepSeek…) | **455 models / 16 engines** | OpenAI BPE only | Open `tokenizer.json` only | BPE vocabs only |
| **Structured requests, tool framing, prompt caching & multimodal** (image/audio/PDF/video) | **Built-in** | No | No | No |
| **Offline pricing, prompt profiling, chunking, trimming & streaming** | **Built-in** | No | No | No |
| **Sub-ms `<1%` sampling + `pread` disk counting (~1 MB RAM)** | **Built-in (all engines)** | No | No | No |
| **Pure Rust · 0 CMake · 10 targets + Browser WASM** | **Yes** | Rust/Python | Rust/Python/Node | Rust/Python |
| **`encode()` / `decode()` vocabulary IDs** | No *(by design)* | Yes | Yes | Yes |

The bundled catalog (**December 2026 snapshot**: `models.dev` + SHA-256-pinned upstream revisions) covers **455 model identifiers** and **185 pinned tokenizer artifacts** across OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI, and speech/embedding checkpoints—including **155 image, 98 audio, 73 PDF, 120 verified chat-template, and 247 priced (42 long-context tiered) profiles**.

## Key Capabilities

- **100% Pure-Rust Native Engines & Special-Token Control**: Zero-CMake default build covering bundled `o200k_base`/`cl100k_base`, pure-Rust Hugging Face `tokenizer.json` (ByteLevel BPE, Metaspace BPE, WordPiece, and Unigram across all 160 pinned `tokenizer.json` artifacts with 100% verified parity), pure-Rust SentencePiece, Tekken/tiktoken ranked BPE, reconstructed Claude DFA, Gemini 4, Grok, Kimi, DashScope, and Inkling H200K—plus `Counter::from_tokenizer_bytes` for private tokenizers and explicit `SpecialTokens::{Default, OrdinaryOnly, AllowAll}` control (`text_with_special`).
- **Dual-Path Throughput (Exact Multi-GB/s + Universal 32B-Halo Sampling & `pread` Disk Sampling)**: Exact counting scales across symmetric and asymmetric cores (**0.8–6.9 GB/s** on 16 MB inputs; **2.5×–42× faster** single-core and **30×–286× faster** 18-core vs single-threaded Hugging Face `tokenizers` `encode_fast`, and **4×–26× faster** multi-core vs multi-threaded `encode_batch_fast` on 1,024-doc batches). For huge texts and multi-GB files on disk, `estimate_sampled` and `estimate_file_sampled` hit **83–337 GB/s** on 16 MB RAM (**0.01%–0.03% actual error**, touching 32 KB) and **142–311 GB/s** directly on 512 MB heterogeneous disk files (~1 MB RAM).
- **Structured Requests, Prompt Caching, Profiling & Comparison**: Canonical `Request` / `RequestCount` with itemized `breakdown` (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`) plus top-level `cached_input_tokens` and `warnings`, per-section token/cost attribution via `profile_request`, side-by-side multi-model `compare`, and adapters for **OpenAI Chat Completions & Responses**, **Anthropic Messages** (with `cache_control` prefix breakpoint tracking), **Google Gemini `generateContent`**, and open-weight multi-turn chat templates. *(Note: populated `reasoning_content` fields are included in message counts.)*
- **Budgeting, Chunking, Trimming, Spans & Streaming**: Fast parallel `text_batch`, O(1)-short-circuited `fits()`, single-pass `truncate()`, exact UTF-8 byte `token_spans()`, overlapped & boundary-aware `chunk_with()`, tool-pair-safe `trim_request()`, cost-capped `BatchPlanner`, `ModelLimits::check()`, and incremental `StreamCounter` (amortized O(N) on prose with flush seams) for live SSE deltas.
- **Overridable Offline Cost Analysis**: Exact integer trillionths-of-a-dollar `PriceSheet` supporting bundled snapshots, custom/merged sheets, batch discounts, and long-context threshold tiers.
- **Multimodal Inputs & Codebase Counting**: Image dimensions/headers (bytes & files), native PDFs (with scanned-PDF warnings), PCM/WAV/FLAC/OGG-Opus/MP3 audio header probing (with opt-in sample-rate resampling), video frame estimation, and `.gitignore`-aware parallel directory counting (`lexcount count-dir`, with `--sampled` for large files).
- **Smart Alias Resolution**: Resolves exact IDs, case-insensitive matches, gateway/provider prefixes (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`), and dated snapshots (automatically downgrading snapshot fallbacks to `estimate`).

## Benchmarks

Measured on Apple M5 Max (18 cores), Rust `1.100`, release profile (`--features parallel,hf-tokenizers`), reporting consistent **decimal GB/s (10⁹ B/s)** medians.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-vs-hf-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-vs-hf-light.svg">
    <img alt="Lexcount Pure-Rust Exact vs Hugging Face tokenizers 0.22" src="docs/assets/benchmarks-vs-hf-light.svg" width="860">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dual-path-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks-dual-path-light.svg">
    <img alt="Lexcount Multi-Engine Exact and Dual-Path Sampling Throughput" src="docs/assets/benchmarks-dual-path-light.svg" width="860">
  </picture>
</p>

> **Benchmark Transparency**: All throughput numbers report **decimal GB/s (`10⁹ B/s`)** medians on Apple M5 Max (18 cores, Rust `1.100`, `--features parallel,hf-tokenizers`, warm pre-opened counters in the Rust direct layer unless noted). Headline 16 MB tables use repeated prose/code corpora; real non-repeated Rust source (`1 MiB src/**/*.rs`, cold singleton init, p95, Python binding overhead, and adversarial unbroken-run streaming) are reported in the expandable tables below. For Path 2 sampling, throughput is **logical input size ÷ time**, with actual **bytes read** reported alongside. Lexcount computes exact token counts (`u64`) without allocating a `Vec<u32>` ID array; Hugging Face `tokenizers` v0.22 has no dedicated count-only API, so the baseline calls `encode_fast(text, false).len()` / `encode_batch_fast(..., false)` with 100% verified exact token-count equality (`lexcount == hf_tokenizers`) on every model. Reproduce locally:
> ```sh
> LEXCOUNT_TEST_CACHE=/path/to/cache LEXCOUNT_BENCH_EXTENDED=1 \
>   cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
> ```

<details>
<summary><strong>Full Benchmark Tables (Exact 1c / 18c, Planning Ops, 16 MB &amp; 512 MB Sampling, and Real 5.09 MB Repo Corpus)</strong></summary>

### Exact Multi-Engine Throughput (Decimal GB/s)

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

### Planning, Cold-Start, Non-Repeated Corpus & Streaming Operations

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

### Path 2 — Stratified Sampling (32B Halo + `pread` Disk Access)

| Model | Exact (16 MB RAM) | `estimate_sampled` (16 MB RAM, 32 KB touched) | Actual Error (95% CI) | Real 5.09 MB Repo Corpus Error | 512 MB Heterogeneous Disk (`pread`, ~1 MB RAM) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `claude-opus-5-5` | 4.95 ms (3.30 GB/s) | **0.05 ms (305.5 GB/s)** | **0.01%** (±0.04%) | **0.21%** (±0.63%) | **1.73 ms (311.1 GB/s)** |
| `gpt-4o` | 4.17 ms (3.92 GB/s) | **0.11 ms (144.8 GB/s)** | **0.01%** (±0.05%) | **0.31%** (±0.70%) | **1.87 ms (289.2 GB/s)** |
| `Qwen/Qwen3.8-27B` | 3.87 ms (4.23 GB/s) | **0.20 ms (83.5 GB/s)** | **0.01%** (±0.05%) | **0.38%** (±0.81%) | **2.25 ms (240.1 GB/s)** |
| `google/gemma-4-12B-it` | 5.97 ms (2.74 GB/s) | **0.05 ms (336.9 GB/s)** | **0.02%** (±0.05%) | **0.38%** (±0.79%) | **3.58 ms (150.8 GB/s)** |
| `gemini-2.5-pro` | 9.47 ms (1.73 GB/s) | **0.12 ms (131.0 GB/s)** | **0.02%** (±0.05%) | **0.40%** (±0.79%) | **3.80 ms (141.9 GB/s)** |
| `BAAI/bge-m3` | 32.27 ms (0.51 GB/s) | **0.19 ms (85.3 GB/s)** | **0.03%** (±0.04%) | **0.47%** (±0.77%) | **3.37 ms (160.2 GB/s)** |

</details>

## Rust Quickstart

```toml
[dependencies]
lexcount = "2.0" # From a local checkout: lexcount = { path = "../lexcount" }
# Optional features: cli, ffi, parallel, wasm, wasm-slim, hf-tokenizers, native-spm
# Minimal text-only / no-fs build: default-features = false, features = ["bundled-openai", "portable-spm"]
```

```rust
use lexcount::{
    BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, Counter, Options, PriceSheet, Rates,
    Usage,
};

fn main() -> Result<(), lexcount::Error> {
    let counter = Counter::new("gpt-4o", Options::default())?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);

    // Batch counting, context checks, and deterministic bin-packing
    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    // Overlapped, paragraph-aware chunking & incremental streaming delta counting
    let chunks = counter.chunk_with(
        "Para one.\n\nPara two.",
        ChunkOptions { max_tokens: 16, overlap_tokens: 2, boundary: ChunkBoundary::Paragraph },
    )?;
    assert!(!chunks.is_empty());

    let mut stream = counter.stream();
    stream.push("Hello ")?;
    stream.push("world")?;
    assert_eq!(stream.tokens()?, 2);

    // User-overridable exact-precision cost estimation
    let sheet = PriceSheet::empty("contract").with_model(
        "gpt-4o",
        Rates { input: Some(2_500_000), output: Some(10_000_000), batch_discount_bps: Some(5_000), ..Default::default() },
    );
    let cost = counter.estimate_cost(&Usage { input: 1_000, output: 200, batch: true, ..Default::default() }, Some(&sheet))?;
    assert_eq!(cost.tier, "batch");
    Ok(())
}
```

Use `CounterPool` to share loaded verified tokenizers across models and threads, `Counter::from_artifact_bytes` for in-memory pinned artifacts, or `Counter::from_tokenizer_bytes` for private/unlisted tokenizers. Setting `exact_text: true` rejects any proxy or snapshot fallback.

## Multi-Language Bindings

All native language bindings link against the same versioned C ABI (`lexcount_v2_*`, defined in [bindings/include/lexcount.h](bindings/include/lexcount.h)). Build the shared library once with `cargo build --release --locked --features ffi,parallel --lib`.

### Python & Node.js / TypeScript

Build host-native packages from the checkout (requires Rust, Python 3.11+, Node 20+, npm; no CMake/C++ needed):

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, compare_text

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "こんにちは"])
    spans = model.token_spans("hello world")  # [(0, 5), (5, 11)]
    profile = model.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(counts, spans, profile["total"], profile["sections"])
    with model.stream() as stream:
        stream.push("Hello ")
        print(stream.push("world"), stream.cost()["total_usd"])

print(compare_text(["gpt-4o", "claude-opus-5-5"], "Hello world"))
```

```ts
import { Counter, compareText } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  const counts = counter.textBatch(["hello world", "こんにちは"]);
  console.log(counts, counter.tokenSpans("hello world"));
  console.log(counter.chunkWith("one two three four", { maxTokens: 3, overlapTokens: 1 }));
  console.log(compareText(["gpt-4o", "claude-opus-5-5"], "Hello world"));
  const stream = counter.stream();
  try {
    stream.push("Hello ");
    console.log(stream.push("world"), stream.finish());
  } finally {
    stream.close();
  }
} finally {
  counter.close();
}
// Supports Explicit Resource Management (`using counter = ...`) on TypeScript 5.2+ / Node 24+.
```

Python and Node also bundle stdlib offline cache provisioning (`from lexcount import cache; cache.install("Qwen/Qwen3-8B", "./tokenizers")` or `import { installTokenizer } from "lexcount-native/cache"`), typed stubs ([Python `.pyi`](bindings/python/lexcount/__init__.pyi), [TypeScript `.d.ts`](bindings/node/index.d.ts)), and `from_tokenizer_bytes` / `from_tokenizer_file`.

### C, C++17, Swift, Ruby & Go

| Language | Entry Point | Example |
| :--- | :--- | :--- |
| **C** | [bindings/include/lexcount.h](bindings/include/lexcount.h) | Direct `lexcount_v2_*` C ABI with explicit `lexcount_v2_free` |
| **C++17** | [bindings/cpp/lexcount.hpp](bindings/cpp/lexcount.hpp) | Header-only RAII (`lexcount::Counter`, `StreamCounter`, `CounterPool`) |
| **Swift** | [bindings/swift/Package.swift](bindings/swift/Package.swift) | SwiftPM package (`Counter`, `StreamCounter`, `CounterPool`) |
| **Ruby** | [bindings/ruby/lib/lexcount.rb](bindings/ruby/lib/lexcount.rb) | Zero-dependency stdlib `Fiddle` wrapper (`Lexcount::Counter.open`) |
| **Go** | [bindings/go/lexcount.go](bindings/go/lexcount.go) | Idiomatic cgo wrapper (`lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`) |

```cpp
// C++17 (header-only: -Ibindings/include -Ibindings/cpp -llexcount)
#include "lexcount.hpp"
auto c = lexcount::Counter::open("gpt-4o", nullptr, true);
auto tokens = c.text_tokens("hello world"); // 2
```

```swift
// Swift (SwiftPM package at bindings/swift)
import Lexcount
let counter = try Counter(model: "gpt-4o", exactText: true)
let tokens = try counter.textTokens("hello world") // 2
```

```ruby
# Ruby (zero-dependency stdlib Fiddle at bindings/ruby)
require "lexcount"
Lexcount::Counter.open("gpt-4o", exact_text: true) { |c| puts c.text("hello world")["tokens"] }
```

```go
// Go (cgo module in bindings/go)
c, err := lexcount.Open("gpt-4o", "", true)
defer c.Close()
tokens, err := c.TextTokens("hello world") // 2
```

### WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # emits dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # emits dist/lexcount-wasm-slim-2.0.0.tgz (no bundled OpenAI tables)
```

WASM exposes bundled tokenizers, `Counter.fromArtifact`, `Counter.fromTokenizer`, `textWithSpecialJson`, `estimateSampledJson`, `checkContextSampledJson`, batching, chunking, `tokenSpansJson`, `profileRequestJson`, `compareTextJson`, `compareRequestJson`, `StreamCounter`, context/cost checks, image/audio/video header counting, and all structured request adapters. See [docs/application.md#webassembly](docs/application.md#webassembly).

## CLI & Offline Tokenizer Cache

```sh
cargo install --path . --locked --features cli,parallel

# Provision, verify, prune, or bundle verified artifacts (uses --cache, LEXCOUNT_CACHE, or OS default cache dir)
lexcount cache install Qwen/Qwen3-8B                               # uses HF_TOKEN if set for gated repos
lexcount cache status Qwen/Qwen3-8B
lexcount cache verify
lexcount cache prune
lexcount cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# Inspect models, count text/codebases, budget/chunk, estimate, profile, price, and compare
lexcount info gpt-4o                                               # model limits, capabilities, and pricing
lexcount -q text gpt-4o "hello world"                              # bare count (`2`) for shell scripts
lexcount --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount text gpt-4o 'hello <|endoftext|> world' --special allow-all
lexcount fits gpt-4o --file prompt.txt --budget 4096
lexcount truncate gpt-4o --file prompt.txt --budget 128 -q
lexcount chunk gpt-4o --file doc.md --max-tokens 512 --overlap 32 --boundary paragraph
lexcount estimate gpt-4o --file big_corpus.txt --max-error 0.01
lexcount count-dir gpt-4o ./src --top 10 --exclude '*.lock' --table
lexcount count-dir gpt-4o ./huge_dataset --sampled --max-error 0.01
lexcount profile gpt-4o --table < request.json                     # auto-detects canonical, OpenAI, Anthropic, or Gemini JSON
lexcount token-spans gpt-4o "hello world"                          # exact UTF-8 byte spans per token
lexcount compare gpt-4o,claude-opus-5-5,gemini-2.5-pro "Compare token counts" --table
lexcount cost gpt-4o --input 10000 --output 2000 --batch           # direct flag pricing (or JSON on stdin)
lexcount batch-jsonl gpt-4o requests.jsonl --output-tokens-per-item 200 --override-model
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
lexcount context gpt-4o 120000 4096
lexcount audio-file gpt-realtime-2.1 clip.flac input --allow-resample
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

## For AI Agents & Automation

- Read [llms.txt](llms.txt) for a compact, machine-readable index of every API, invariant, binding, and CLI command.
- Read [AGENTS.md](AGENTS.md) before modifying code, adding models, or extending the C ABI / bindings.

## Testing & Verification

```sh
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib   # includes exhaustive 39,850-input Claude sweep
LEXCOUNT_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored
```

[Release Verification](docs/verification.md) · [Architecture](docs/architecture.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [License](LICENSE) · [Notices](NOTICE)
