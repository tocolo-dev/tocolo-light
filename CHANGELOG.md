# Changelog

## 2.0.0 · December 6, 2026

- The default Rust library uses portable SentencePiece (with protobuf-driven normalization instead of hardcoded model lists) and supports all six pinned model files without CMake. The opt-in native reference remains available for independent comparisons.
- Rust applications can load verified artifact bytes directly (`Counter::from_artifact_bytes`), load arbitrary custom local tokenizers (`Counter::from_tokenizer_bytes` / `from_tokenizer_file`), use a shared `CounterPool`, run optional `rayon`-backed parallel batches (`parallel` feature), track incremental SSE output deltas (`StreamCounter`), and target WebAssembly with full API parity.
- Unified C ABI under `lexcount_v2_*` (including `lexcount_v2_abi_version`, `lexcount_v2_counter_info`, scalar/packed text batches, and in-memory media buffers). Python wheels include `py.typed` and `.pyi` stubs; Node/TS definitions align with Rust types and expose `pdfFile` / `pdfBytes`, `audioFile` / `audioBytes`, `video`, and `chunkWith`.
- Unified `src/request/` engine provides canonical `Request` / `RequestCount` itemized breakdowns (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`, `warnings`) plus real-world OpenAI Chat & Responses, Anthropic Messages (multi-turn, tools, images, PDFs), Google Gemini (`inlineData`), and open-weight multi-turn chat adapters (Ergo, Qwen, DeepSeek, GLM, Mistral, Kimi).
- The library provides model limits, overflow checks, incremental `truncate()`, overlapped & semantic-boundary `chunk_with()`, cost-capped `BatchPlanner::plan_with_costs()`, smart gateway/provider/snapshot alias resolution, and overridable offline `PriceSheet` estimation with batch discounts and long-context threshold tiers.
- Expanded multimodal support adds pure-Rust FLAC/OGG-Opus/MP3 audio header probing, opt-in sample-rate resampling (`allow_resample`), `Counter::video()`, `PdfRule::OpenAi` + scanned-PDF warnings, and `GeminiTiled`/`QwenVl28`/`Llama4Vision`/`GemmaVision` image formulas.
- The CLI `cache` subcommand supports `status`, `install` (with `HF_TOKEN` for gated repos), `install-provider`, `verify`, `prune`, and air-gapped `bundle` / `import`. Native archives include dependency notices, thin-LTO stripped release builds, and relocatable macOS library identifiers.

[Measurement results](docs/verification.md) · [Earlier releases and coverage history](docs/coverage.md) · [Feature guide](docs/application.md)
