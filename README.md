# Lexcount

Lexcount is an MIT-licensed, pure-Rust library for **offline, model-aware token counting, request budgeting, and cost estimation**. Rust, Python, Node.js, TypeScript, C, and WebAssembly consumers share the same compiled counting core. Counting makes **zero network calls** and requires no API keys or model weights.

The catalog covers **455 model identifiers** across OpenAI, Anthropic, Google, Qwen/Alibaba, Mistral, DeepSeek, Kimi/Moonshot, GLM/Z.ai, MiniMax, Cohere, Amazon Bedrock/Ergo, xAI, Meta, NVIDIA, LiquidAI, IBM Granite, AllenAI, Baidu, Tencent, StepFun, Reflection, InclusionAI, and speech/embedding checkpoints—including **95 audio, 133 image, 68 PDF, and 261 priced (42 long-context tiered) profiles**. Every count explicitly reports `quality` (`exact`, `formula`, or `estimate`) and `method`. [All model IDs](docs/models.md) · [Accuracy & coverage](docs/coverage.md) · [Agent & contributor guide](AGENTS.md)

## Key Capabilities

- **Exact & Model-Aware Text Counting**: Bundled `o200k_base`/`cl100k_base`, pure-Rust SentencePiece (zero CMake/C++), Hugging Face `tokenizer.json`, Tekken/tiktoken ranked BPE, reconstructed Claude DFA, Gemini 4, Grok, Kimi, DashScope, and Inkling H200K—plus `Counter::from_tokenizer_bytes` for arbitrary unlisted/private tokenizers.
- **Structured Requests & Tools**: Canonical `Request` / `RequestCount` with itemized breakdowns (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`, `warnings`) plus adapters for **OpenAI Chat Completions & Responses**, **Anthropic Messages**, **Google Gemini `generateContent`**, and open-weight multi-turn chat templates.
- **Batching, Shaping, Trimming, Limits & Streaming**: Fast `text_batch` (with optional `rayon` parallelism), O(1)-short-circuited `fits()`, incremental `truncate()`, overlapped & boundary-aware `chunk_with()`, tool-pair-safe conversation trimming (`trim_request`), cost-capped `BatchPlanner`, `ModelLimits::check()`, and O(N) incremental `StreamCounter` for live SSE deltas.
- **Overridable Offline Cost Analysis**: Exact integer trillionths-of-a-dollar `PriceSheet` supporting bundled snapshots, custom/merged sheets, batch discounts, and long-context threshold tiers.
- **Multimodal Inputs**: Image dimensions/headers (bytes & files), native PDFs (with scanned-PDF warnings), PCM/WAV/FLAC/OGG-Opus/MP3 audio header probing (with opt-in sample-rate resampling), and video frame estimation.
- **Smart Alias Resolution**: Resolves exact IDs, case-insensitive matches, gateway/provider prefixes (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`), and dated snapshots (automatically downgrading snapshot fallbacks to `estimate`).

## Rust Quickstart

```toml
[dependencies]
lexcount = { path = "../lexcount" }
# Optional features: cli, ffi, parallel, wasm, native-spm
# Minimal text-only / no-fs build: default-features = false, features = ["portable-spm"]
```

```rust
use lexcount::{
    BatchOrder, BatchPlanner, ChunkBoundary, ChunkOptions, Counter, Options, PriceSheet, Rates,
    Usage,
};

fn main() -> Result<(), lexcount::Error> {
    let counter = Counter::new("gpt-4o", Options::default())?;
    assert_eq!(counter.text("hello world")?.tokens, 2);

    // Batch counting, context checks, and deterministic bin-packing
    let tokens = counter.text_batch(&["hello world", "summarize this"])?;
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    let batches = BatchPlanner { max_tokens: 256, max_items: 8, overhead_tokens: 0 }
        .plan(&tokens, BatchOrder::FirstFitDecreasing)?;
    assert_eq!(batches.len(), 1);

    // Overlapped, paragraph-aware chunking & streaming delta counting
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

Use `CounterPool` to share loaded verified tokenizers across models/threads, `Counter::from_artifact_bytes` for in-memory pinned artifacts, or `Counter::from_tokenizer_bytes` for private/unlisted tokenizers. Setting `exact_text: true` rejects any proxy or snapshot fallback.

## Python & Node.js / TypeScript

Build host-native packages from the checkout (requires Rust, Python 3.11+, Node 20+, npm; no CMake/C++ needed):

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter, CounterPool

with Counter("gpt-4o") as model:
    counts = model.text_batch(["hello world", "こんにちは"])
    req = model.chat_detailed({
        "temperature": 0.2,
        "messages": [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
    })
    print(req["total"], req["breakdown"])
    print(model.cost({"input": 1_000, "output": 100})["total_usd"])
    with model.stream() as stream:
        stream.push("Hello ")
        print(stream.push("world"), stream.cost()["total_usd"])
```

```ts
import { Counter } from "lexcount-native";

using counter = new Counter("gpt-4o");
const counts = counter.textBatch(["hello world", "こんにちは"]);
console.log(counter.planBatchWithCosts(counts, [250, 250], 500, { max_tokens: 256, max_items: 8 }));
console.log(counter.chunkWith("one two three four", { maxTokens: 3, overlapTokens: 1 }));
using stream = counter.stream();
stream.push("Hello ");
console.log(stream.push("world"), stream.finish());
```

Python and Node also support `Counter.from_tokenizer_bytes` / `from_tokenizer_file` (`Counter.fromTokenizerBytes` / `fromTokenizerFile`) for arbitrary local tokenizers, plus opt-in stdlib cache provisioning (`from lexcount import cache; cache.install("Qwen/Qwen3-8B", "./tokenizers")` or `python -m lexcount.cache --cache ./tokenizers install Qwen/Qwen3-8B`, and `import { installTokenizer } from "lexcount-native/cache"` in Node) so Python/Node users never need the Rust CLI. See [docs/application.md](docs/application.md), [Python stubs](bindings/python/lexcount/__init__.pyi), [TypeScript definitions](bindings/node/index.d.ts), and the unified `lexcount_v2_*` [C header](bindings/include/lexcount.h).

## WebAssembly

```sh
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
python3 scripts/package_wasm.py         # emits dist/lexcount-wasm-2.0.0.tgz
python3 scripts/package_wasm.py --slim  # emits dist/lexcount-wasm-slim-2.0.0.tgz (no bundled OpenAI tables)
```

WASM exposes bundled tokenizers, `Counter.fromArtifact`, `Counter.fromTokenizer`, batching, chunking, context/cost checks, image/audio/video header counting, and all structured request adapters. See [docs/application.md#webassembly](docs/application.md#webassembly).

## CLI & Offline Tokenizer Cache

```sh
cargo install --path . --locked --features cli

# Provision, verify, prune, or bundle verified artifacts for air-gapped servers
lexcount --cache ./tokenizers cache install Qwen/Qwen3-8B          # uses HF_TOKEN if set for gated repos
lexcount --cache ./tokenizers cache status Qwen/Qwen3-8B
lexcount --cache ./tokenizers cache verify
lexcount --cache ./tokenizers cache prune
lexcount --cache ./tokenizers cache bundle -o airgap.lxc Qwen/Qwen3-8B
lexcount --cache ./offline_cache cache import airgap.lxc

# Count text, structured requests, media, context, cost, batch JSONL files, and side-by-side comparisons
lexcount --cache ./tokenizers --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount compare gpt-4o,claude-sonnet-4-6,gemini-2.5-pro "Compare token counts" --table
lexcount batch-jsonl gpt-4o requests.jsonl --output-tokens-per-item 200
lexcount trim-request gpt-4o --max-tokens 4096 --reserved-output 512 < request.json
lexcount context gpt-4o 120000 4096
lexcount audio-file gpt-realtime-2.1 clip.flac input --allow-resample
lexcount video gemini-2.5-pro 10000 --fps 1.0
```

## Performance (macOS arm64, `--release --features parallel`)

Reproduce locally with `cargo run --release --features parallel --example bench_suite`:

| Benchmark | Median | Notes |
| --- | ---: | --- |
| `gpt-4o` (`o200k_base`) — 82 B ASCII | 0.21 µs | 349–395 MiB/s ASCII / 235–253 MiB/s mixed Unicode (66 KB) |
| `gpt-4o` single 1 MB doc (`rayon` intra-doc) | 0.48 ms | **2,075 MiB/s (>2.0 GiB/s)** at zero-crossing boundaries |
| `text-embedding-3-small` (`cl100k_base`) — 82 B ASCII | 0.17 µs | 470–534 MiB/s ASCII / 283–308 MiB/s mixed Unicode (66 KB) |
| `claude-opus-5-5` (reconstructed DFA) — 82 B ASCII | 0.58 µs | 384–416 MiB/s ASCII / 235–279 MiB/s mixed Unicode (66 KB) |
| `mistral-large-4` (Tekken, cached) — 66 KB | 0.21 ms | 485–518 MiB/s ASCII / 310.8 MiB/s mixed Unicode |
| `qwen-max` (`tiktoken`, cached) — 66 KB | 0.23 ms | 538.9 MiB/s ASCII / 268–283 MiB/s mixed Unicode |
| `Qwen3-0.6B` (`tokenizer.json`, native BPE) — 66 KB | 0.20 ms | 584.9 MiB/s ASCII / 323.8 MiB/s mixed Unicode |
| `Llama-3.3-70B` (`tokenizer.json`, native BPE) — 66 KB | 0.19 ms | 519–543 MiB/s ASCII / 355.5 MiB/s mixed Unicode |
| `Llama-4-Maverick` (`tokenizer.json`, native BPE) — 66 KB | 0.18 ms | 520.3 MiB/s ASCII / 373.5 MiB/s mixed Unicode |
| `glm-4.5` (`tokenizer.json`, native BPE) — 66 KB | 0.20 ms | 435.6 MiB/s ASCII / 327.9 MiB/s mixed Unicode |
| `DeepSeek-V3.2` (`tokenizer.json`, native 3-stage BPE) — 66 KB | 0.26 ms | 359–374 MiB/s ASCII / 252.8 MiB/s mixed Unicode |
| `gemma-4-12B-it` (`tokenizer.json`, native Metaspace BPE) — 66 KB | 0.42 ms | 157.8 MiB/s ASCII / 158.4 MiB/s mixed Unicode |
| `Amazon-FMR/Ergo` (`tokenizer.json`, native Metaspace BPE) — 66 KB | 0.47 ms | 138.6 MiB/s ASCII / 141.4 MiB/s mixed Unicode |
| `bge-large-en-v1.5` (`tokenizer.json`, native WordPiece) — 66 KB | 0.80 ms | 267.4 MiB/s ASCII / 82.3 MiB/s mixed Unicode |
| `bge-m3` (`tokenizer.json`, native Unigram) — 66 KB | 1.95 ms | 58.4 MiB/s ASCII / 33.7 MiB/s mixed Unicode |
| `kimi-k2.6` (`tiktoken`, cached) — 66 KB | 0.43 ms | 347.6 MiB/s ASCII / 154.7 MiB/s mixed Unicode |
| `Inkling-2-Mini` (`tml_h200k`, cached) — 66 KB | 0.49 ms | 232.3 MiB/s ASCII / 133.0 MiB/s mixed Unicode |
| `gemini-2.0-flash` (SentencePiece BPE, cached) — 66 KB | 0.63 ms | 107.2 MiB/s ASCII / 104.8 MiB/s mixed Unicode |
| `text_batch` (1,024 docs, `rayon`) | 0.21–0.25 ms | ~4.2–5.0M docs/sec |
| `fits()` O(1) short-circuit (265 KB) | <0.001 µs | skips tokenization |
| `truncate()` single-pass prefix hint (265 KB → 128 tok) | 4.92–5.04 µs | single-pass BPE/Metaspace/SPM prefix hint |
| `chunk_with()` (271 KB → 512-tok paragraphs) | 1.06 ms | single-pass O(N) `token_spans` chunker (**5× faster**) |
| `trim_request()` (120 turns, 12.9k → 4.3k tok) | 0.36 ms | estimate-seeded exact search |
| `StreamCounter` (200 SSE deltas) | 0.08–0.11 ms | ~2× faster than full recount |

## Testing & Verification

```sh
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib   # includes exhaustive 39,850-input Claude sweep
LEXCOUNT_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored
```

[Release verification](docs/verification.md) · [Architecture](docs/architecture.md) · [Changelog](CHANGELOG.md) · [License](LICENSE) · [Notices](NOTICE)
