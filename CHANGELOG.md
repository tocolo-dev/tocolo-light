# Changelog

All notable changes to Tocolo Light are documented in this file.

## [0.1.0] — Unreleased Prototype

### Unified Engine (`tocolo-light-v3`)
- **All-26 + `Universal` L2-resident scorer**: `192 KiB` active long-text working set (`Pair2 + Tagged Four64`), short-text precision (`Words128K + ShortTri32` for `<= 512 B`), single-buffer `GROUP=64` reads, `mix24` sampling above `128 KiB`, and embedded uniform-run protection.
- **Held-out accuracy (`policy19`)**: **1.2%–2.76% WAPE** across all 26 families (19 exact + 7 closed-source proxies, all `<= 5%`), and **8.87% WAPE** zero-arg via `Profile::Universal` (vs `34.2%` for `chars / 4`), at **19×–337× faster** than exact BPE.
- **Model routing**: 593 catalog aliases, 1-word provider shorthands (`"gpt"`, `"claude"`, `"gemini"`, `"llama"`, `"qwen"`, `"deepseek"`, `"mistral"`, `"grok"`, `"glm"`, `"kimi"`, `"cohere"`), and never-crash `Estimator::for_model` / `--loose` with `Universal` fallback.
- **Single-pass 11-profile `tokens_range`**: L2-friendly `PfBatch` hit-list accumulator computing `(low, median, high)` across `Universal` + 10 frontier profiles (`1.07×–2.55×` faster than 11 individual calls, 100% bit-exact).
- **Pre-paged `TLR1` `src/runs.bin`**: Shrinks Unicode repeated-scalar tables from `1.65 MiB` to `418 KiB` (100% bit-exact), bringing `.crate` down to `3.8 MiB` compressed (`7.6 MiB` unpacked).

### Streaming, Splicing, RAG Chunking, Chat, Tools & Media
- **O(1) `Stream` (40 B) + `Stream::resume` (`1.7 ns`) + `ByteStream`** (arbitrary UTF-8 byte splits with atomic error rollback) + `core::fmt::Write`.
- **O(1) associative `Fragment` monoid (64 B)**: `join` (`25.0 ns`), parity-invariant `averaged_tokens` (`26.8 ns`), and `splice` (`64.1 ns`).
- **Boundary-aware overlapping RAG chunking**: `SplitBoundary::{Char, Word, Line, Paragraph}`, `ChunkOptions`, `prefix_within_tokens_at`, `truncate_at`, and `chunks_with`.
- **Zero-alloc request accounting**: `chat_tokens`, `chat_estimate`, `tools_tokens`, `fit_messages` (O(N) sliding-window eviction), `request_tokens`, and 5–10 ns metadata-only `media::Profile` (image, audio, video across GPT-5.4/5.5/6, Claude, Gemini 2.5–4, Gemma 4, Llama 4, Qwen).

### Edge WASM, CLI, 10 Language Bindings & Playground
- **Sub-1 MiB edge WASM (`tocolo-light/universal`)**: `universal-only` Cargo feature yields `813.5 KiB` raw / `671.8 KiB` gz9 (`7.73 ms` Node cold start, dedicated `universal.d.ts`, fits Cloudflare Workers Free Tier's `1 MiB` compressed cap). Full all-26 synchronous WASM stays at `7.21 MiB` (under V8's `8 MiB` sync-compile cap).
- **CLI profiler (`tocolo-light`)**: `--dir`, repeatable `--file`, `--top N`, `--lines`, `--jsonl`, `--chunks MAX [--overlap N] [--split ...]`, `--compare`, `--range`, `--chat` (with automatic `"tools"` support), `--media`, `--fits`, `--truncate`, `--loose`, `--families`, `--v1`.
- **10 language bindings**: Rust, C, C++17, Python (`portable` + CPython 3.10+ `abi3` accelerator for macOS, Linux `manylinux_2_28`, and Windows MSVC), JS/TS (ESM, CJS, browser, universal, `tsc --strict`), Go, Swift, Ruby, Java/Kotlin, and C#/.NET, plus relocatable `pkg-config`, CMake, and Homebrew packaging.
- **5-tab offline WASM Playground** (`examples/playground.html`): Estimate & Truncate, Compare Models, Chunking Lab (live overlap highlighting), Chat Messages, and Media Calculator, plus 10-language static landing page (`site/index.html`) and 5 README languages (`en`, `zh-CN`, `ja`, `ko`, `es`).
- **Legacy v1 preserved**: `tocolo_light::v1`, `--v1`, `tocolo_light_v1_*`, and `V1Estimator` retain 100% parity with the 66-case `tests/contract.tsv`.
