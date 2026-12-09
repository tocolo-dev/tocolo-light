# Lexcount

**English** · [中文](docs/i18n/README.zh-CN.md) · [日本語](docs/i18n/README.ja.md) · [Español](docs/i18n/README.es.md) · [Français](docs/i18n/README.fr.md) · [한국어](docs/i18n/README.ko.md)

Lexcount is an MIT-licensed, pure-Rust library for **offline, model-aware token counting, UTF-8 byte-span extraction, request budgeting, prompt profiling, and cost estimation**. Rust, Python, Node.js, TypeScript, C, C++17, Swift, Ruby, Go, and WebAssembly consumers share the same compiled counting core. Counting makes **zero network calls** and requires no API keys, CMake, C++ build toolchains, or model weights. *(Scope note: Lexcount intentionally focuses on counts, exact source byte spans, and request/cost budgeting rather than vocabulary-ID `decode()`, enabling uniform support across both open-weight checkpoints and closed models like Claude, Grok, and Gemini 4.)*

The catalog (**December 2026 snapshot**: `models.dev` + SHA-256-pinned upstream revisions) covers **455 model identifiers** and **185 pinned tokenizer artifacts** across OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI, and speech/embedding checkpoints—including **149 image, 95 audio, 68 PDF, 120 verified chat-template, and 261 priced (42 long-context tiered) profiles**. Every count explicitly reports `quality` (`exact`, `formula`, or `estimate`) and `method`.

> **Quick Navigation**: [Model Catalog](docs/models.md) · [Accuracy & Coverage](docs/coverage.md) · [Feature Guide](docs/application.md) · [Architecture](docs/architecture.md) · [For AI Agents (`llms.txt`)](llms.txt) · [Contributor & Agent Guide (`AGENTS.md`)](AGENTS.md)

## Key Capabilities

- **100% Pure-Rust Native Tokenizer Engines & Special-Token Control**: Zero-CMake default build covering bundled `o200k_base`/`cl100k_base`, pure-Rust Hugging Face `tokenizer.json` (ByteLevel BPE, Metaspace BPE, WordPiece, and Unigram across all 160 pinned Hugging Face repos), pure-Rust SentencePiece, Tekken/tiktoken ranked BPE, reconstructed Claude DFA, Gemini 4, Grok, Kimi, DashScope, and Inkling H200K—plus `Counter::from_tokenizer_bytes` for private tokenizers and explicit `SpecialTokens::{Default, OrdinaryOnly, AllowAll}` control (`text_with_special`).
- **Dual-Path Throughput (Exact Multi-GiB/s + Universal 32B-Halo Sampling & `pread` Disk Sampling)**: Exact counting scales monotonically across symmetric and asymmetric cores (**1.4–6.1 GB/s** on large inputs; **13.2×–14.8×** on 18-core Apple Silicon). For massive texts, datasets, and multi-GB files on disk, `estimate_sampled` and `estimate_file_sampled` (safe random-access `pread` / `seek_read` without loading the full file into RAM) pair jittered binary-tree stratified sampling with a **32-byte context halo** (partition-of-unity `token_spans` on span-capable engines, telescoping frame-free left-halo on Claude DFA, Unigram, and all other engines) and Taylor-linearized successive-differences 95% confidence bounds (`lower_bound_95` / `upper_bound_95`), hitting **74–141+ GB/s** at **0.01%–0.03% actual error** on 16 MB (touching ~32 KB = 0.20%) and **147–321+ GB/s** directly on 512 MB disk files (~1 MB RAM). For pushing large context windows safely to the limit, `check_context_sampled` gates on conservative ~3.9σ bounds and automatically escalates to exact counting only inside the narrow uncertainty band near the limit.
- **Structured Requests, Prompt Caching, Profiling & Comparison**: Canonical `Request` / `RequestCount` with itemized breakdowns (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`, `cached_input_tokens`, `warnings`), per-section token/cost attribution via `profile_request`, side-by-side multi-model `compare`, and adapters for **OpenAI Chat Completions & Responses**, **Anthropic Messages** (with `cache_control` prefix breakpoint tracking), **Google Gemini `generateContent`**, and open-weight multi-turn chat templates. *(Note: populated `reasoning_content` fields are included in message counts.)*
- **Budgeting, Chunking, Trimming, Spans & Streaming**: Fast parallel `text_batch`, O(1)-short-circuited `fits()`, single-pass `truncate()`, exact UTF-8 byte `token_spans()`, overlapped & boundary-aware `chunk_with()`, tool-pair-safe `trim_request()`, cost-capped `BatchPlanner`, `ModelLimits::check()`, and O(N) incremental `StreamCounter` for live SSE deltas.
- **Overridable Offline Cost Analysis**: Exact integer trillionths-of-a-dollar `PriceSheet` supporting bundled snapshots, custom/merged sheets, batch discounts, and long-context threshold tiers.
- **Multimodal Inputs & Codebase Counting**: Image dimensions/headers (bytes & files), native PDFs (with scanned-PDF warnings), PCM/WAV/FLAC/OGG-Opus/MP3 audio header probing (with opt-in sample-rate resampling), video frame estimation, and `.gitignore`-aware parallel directory counting (`lexcount count-dir`, with `--sampled` for large files).
- **Smart Alias Resolution**: Resolves exact IDs, case-insensitive matches, gateway/provider prefixes (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`), and dated snapshots (automatically downgrading snapshot fallbacks to `estimate`).

## Rust Quickstart

```toml
[dependencies]
lexcount = { path = "../lexcount" }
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
// Go (cgo module at bindings/go)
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

WASM exposes bundled tokenizers, `Counter.fromArtifact`, `Counter.fromTokenizer`, batching, chunking, `tokenSpansJson`, `profileRequestJson`, `compareTextJson`, `compareRequestJson`, context/cost checks, image/audio/video header counting, and all structured request adapters. See [docs/application.md#webassembly](docs/application.md#webassembly).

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

## Performance (18-core Apple Silicon, `--release --features parallel`)

Reproduce locally with `cargo run --release --features parallel --example bench_suite`:

| Model / Engine | 82 B Latency | 1 MB Throughput | 16.6 MB Throughput |
| :--- | ---: | ---: | ---: |
| `Qwen/Qwen3.8-27B` (native `tokenizer.json` BPE) | 0.20 µs | 2.78 GiB/s | **6.09 GB/s** |
| `Llama-3.3-70B` (native `tokenizer.json` BPE) | 0.19 µs | 2.65 GiB/s | **5.87 GB/s** |
| `gpt-4o` (`o200k_base`, bundled BPE) | 0.21 µs | 3.02 GiB/s | **5.04 GB/s** |
| `text-embedding-3-small` (`cl100k_base`, bundled BPE) | 0.17 µs | 3.37 GiB/s | **4.99 GB/s** |
| `DeepSeek-V4.1-Flash` (native 3-stage BPE) | 0.26 µs | 2.55 GiB/s | **4.56 GB/s** |
| `bge-large-en-v1.5` (native WordPiece) | 0.55 µs | 2.34 GiB/s | **3.67 GB/s** |
| `claude-opus-5-5` (reconstructed DFA) | 0.58 µs | 2.50 GiB/s | **3.52 GB/s** |
| `GLM-5.3-Flash` / `mistral-large-2512` (BPE / Tekken) | 0.20 µs | 2.67–2.95 GiB/s | **>4.0 GB/s** |
| `gemma-4-12B-it` (native Metaspace BPE) | 0.42 µs | 1.81 GiB/s | **2.17 GB/s** |
| `Amazon-FMR/Ergo` (native Metaspace BPE) | 0.47 µs | 1.45 GiB/s | **1.97 GB/s** |
| `gemini-2.5-pro` (pure-Rust SentencePiece BPE) | 0.63 µs | 1.05 GiB/s | **1.38 GB/s** |
| `bge-m3` (native Unigram Viterbi) | 1.10 µs | 550 MiB/s | **>650 MB/s** |

| Operations & Planning | Median | Notes |
| :--- | ---: | :--- |
| `text_batch` (1,024 docs, `rayon`) | 0.21–0.25 ms | ~4.2–5.0M docs/sec |
| `fits()` O(1) short-circuit (265 KB) | <0.001 µs | Skips tokenization via length bounds |
| `truncate()` single-pass prefix hint (265 KB → 128 tok) | 4.92–5.04 µs | Zero full-document decode |
| `chunk_with()` (271 KB → 512-tok paragraphs) | 1.06 ms | Single-pass O(N) `token_spans` chunker |
| `trim_request()` (120 turns, 12.9k → 4.3k tok) | 0.36 ms | Estimate-seeded exact search, tool-pair safe |
| `StreamCounter` (200 SSE deltas) | 0.08–0.11 ms | Incremental boundary-reparse |

### High-Bandwidth / Low-Energy Sampling Path (32-Byte Halo + `pread` Disk Sampling)

| Model | Exact (16 MB) | `estimate_sampled` (16 MB, 18c) | Actual Error (95% CI) | 512 MB Disk (`estimate_file_sampled`, `pread`) |
| :--- | ---: | ---: | ---: | ---: |
| `gpt-4o` | 4.07 ms (4.02 GB/s) | **0.16 ms (100.6 GB/s)** | **0.01%** (±0.05%, 32 KB) | **1.92 ms (279 GB/s)** · ~1 MB RAM |
| `Qwen/Qwen3.8-27B` | 4.00 ms (4.09 GB/s) | **0.22 ms (74.3 GB/s)** | **0.01%** (±0.05%, 32 KB) | **2.37 ms (226 GB/s)** · ~1 MB RAM |
| `google/gemma-4-12B-it` | 6.58 ms (2.49 GB/s) | **0.12 ms (141.4 GB/s)** | **0.02%** (±0.05%, 32 KB) | **3.18 ms (169 GB/s)** · ~1 MB RAM |
| `claude-opus-5-5` | 4.81 ms (3.41 GB/s) | **0.12 ms (140.7 GB/s)** | **0.01%** (±0.04%, 32 KB) | **1.67 ms (321 GB/s)** · ~1 MB RAM |
| `gemini-2.5-pro` | 10.21 ms (1.60 GB/s) | **0.17 ms (95.3 GB/s)** | **0.02%** (±0.05%, 32 KB) | **3.65 ms (147 GB/s)** · ~1 MB RAM |
| `BAAI/bge-m3` | 35.41 ms (0.46 GB/s) | **0.15 ms (106.7 GB/s)** | **0.03%** (±0.04%, 32 KB) | **3.41 ms (157 GB/s)** · ~1 MB RAM |

*On a genuinely non-repeated 4.36 MB (1.36M–1.92M token) heterogeneous corpus of the full repository (Rust, Markdown, Python, JSON, multilingual), default `estimate_sampled` converged below 1% CI (±0.63%–±0.79%) with **0.05%–0.39% actual error** across all 6 architectures (`claude-opus-5-5`: -0.09%, `BAAI/bge-m3`: -0.05%). On 1 GB macro-heterogeneous in-RAM inputs (311M–460M tokens), `estimate_sampled` completes in **0.94–3.24 ms** (332–1,147 GB/s effective).*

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
