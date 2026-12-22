# Changelog

All notable changes to Tocolo Light are documented in this file.

## [0.1.0] — Unreleased Prototype

### Unified Engine (`tocolo-light-v3`)
- **All-26 + `Universal` L2-resident scorer (`TLV3` v4)**: `192 KiB` active long-text working set (`Pair2 + Tagged Four64` with hoisted `ILP2` dual accumulators across contiguous and sampled kernels), 4-way SWAR `Words128K` with inline single-`u64` `Universal` counts (`256 KiB` shared `WORD_QUADS` storing `(tag13 << 3) | u_cnt` — retaining 80.4% of top-128K words vs 63.1% for 1-way, cutting short-text L2 to `512 KiB` on `Universal` and `576 KiB` on specific families; out-of-line `Mode::Balanced <= 256 B` extension cutting `129..=256 B` WAPE `4.62% → 3.69%`; `ILP2`-unrolled `Pair2`-deduplicated fallback), `ShortTri32`, single-buffer `GROUP=64` reads, `mix24` sampling above `128 KiB`, and embedded uniform-run protection.
- **Held-out accuracy (`policy19`)**: **1.2%–2.76% WAPE** across all 26 families (19 exact + 7 closed-source proxies, all `<= 5%`), and **8.87% WAPE** zero-arg via `Profile::Universal` (vs `34.2%` for `chars / 4`), at **19×–337× faster** than exact BPE.
- **Model routing**: 593 catalog aliases, 1-word provider shorthands (`"gpt"`, `"claude"`, `"gemini"`, `"llama"`, `"qwen"`, `"deepseek"`, `"mistral"`, `"grok"`, `"glm"`, `"kimi"`, `"cohere"`), and never-crash `Estimator::for_model` / `--loose` with `Universal` fallback.
- **Single-pass 11-profile `tokens_range`**: L2-friendly `PfBatch` hit-list accumulator computing `(low, median, high)` across `Universal` + 10 frontier profiles (`1.07×–2.55×` faster than 11 individual calls, 100% bit-exact).
- **Pre-paged `TLR1` `src/runs.bin` + 4-way SWAR `TLV3` v4**: Shrinks Unicode repeated-scalar tables from `1.65 MiB` to `418 KiB` and `src/v3/shared.bin` from `480 KiB` to `352 KiB`, bringing `.crate` down to `3.6 MiB` compressed (`7.5 MiB` unpacked).

### Streaming, Splicing, RAG Chunking, Chat, Tools & Media
- **O(1) `Stream` (40 B) + `Stream::resume` (`1.7 ns`) + `ByteStream`** (arbitrary UTF-8 byte splits with atomic error rollback; algebraic `Pair2` cancellation + direct register fast paths cutting 4-byte SSE `Stream::push` to `~3.8 ns`, `-46%`; zero-copy pure-ASCII `ByteStream::push_bytes` fast path cutting 4-byte ASCII pushes `-16%`) + `core::fmt::Write`.
- **Zero-alloc L2-tiled batch scoring (`tokens_batch_into` + `tocolo_light_v3_tokens_batch`)**: 3-pass cache-localized scheduling in 512-item tiles (short `Words128K`, medium `ShortTri32`, long `192 KiB` core) cutting mixed-length batch latency `-12%` to `-14%` across Rust, C ABI, Python `abi3` (`count_v3_batch`), and CLI `--lines`, 100% bit-exact with single-item `tokens`.
- **O(1) associative `Fragment` monoid (64 B)**: `Pair2`-deduplicated `Fragment::prepare` (`1.43×` faster, cutting `Pair2` loads in half), `join` (`25.0 ns`), parity-invariant `averaged_tokens` (`26.8 ns`), and `splice` (`64.1 ns`).
- **Boundary-aware overlapping RAG chunking**: `SplitBoundary::{Char, Word, Line, Paragraph}`, `ChunkOptions`, `prefix_within_tokens_at`, `truncate_at`, and `chunks_with`.
- **Zero-alloc request accounting**: `chat_tokens`, `chat_estimate`, `tools_tokens`, `fit_messages` (O(N) sliding-window eviction), `request_tokens`, and 5–10 ns metadata-only `media::Profile` (image, audio, video across GPT-5.4/5.5/6, Claude, Gemini 2.5–4, Gemma 4, Llama 4, Qwen).

### Edge WASM, CLI, 10 Language Bindings & Playground
- **Sub-500 KiB gzipped edge WASM (`tocolo-light/universal`) & opt-in `universal-slim`**: `universal-only` yields `634.4 KiB` raw / `494.3 KiB` gz9 (100% bit-exact with full `Profile::Universal`, fits Cloudflare Workers Free Tier's `1 MiB` cap with >50% headroom); opt-in `--features universal-slim` rank-folds `WORD_QUADS` to `64K` and omits `ShortTri32` at zero `.crate` cost (**`440.8 KiB` raw / `314.8 KiB` gz9** WASM, `320 KiB` L2, `20–25%` faster on short/medium prompts). Full all-26 synchronous WASM is `7.07 MiB` (under V8's `8 MiB` sync-compile cap).
- **CLI profiler (`tocolo-light`)**: `--dir` (zero-dep parallel scanning via `std::thread::scope` for `>= 32` files with deterministic sorted output), repeatable `--file`, `--top N`, `--lines`, `--jsonl`, `--chunks MAX [--overlap N] [--split ...]`, `--compare`, `--range`, `--chat` (with automatic `"tools"` support), `--media`, `--fits`, `--truncate`, `--loose`, `--families`, `--v1`.
- **10 language bindings**: Rust, C, C++17, Python (`portable` + CPython 3.10+ `abi3` accelerator for macOS, Linux `manylinux_2_28`, and Windows MSVC), JS/TS (ESM, CJS, browser, universal, `tsc --strict`), Go, Swift, Ruby, Java/Kotlin, and C#/.NET, plus relocatable `pkg-config`, CMake, and Homebrew packaging.
- **5-tab offline WASM Playground** (`examples/playground.html`): Estimate & Truncate, Compare Models, Chunking Lab (live overlap highlighting), Chat Messages, and Media Calculator, plus 10-language static landing page (`site/index.html`) and 5 README languages (`en`, `zh-CN`, `ja`, `ko`, `es`).
- **Legacy v1 preserved**: `tocolo_light::v1`, `--v1`, `tocolo_light_v1_*`, and `V1Estimator` retain 100% parity with the 66-case `tests/contract.tsv`.
