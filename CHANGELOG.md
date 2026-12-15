# Changelog

Tocolo was developed under the name Lexcount. Versions through 2.0.0 and the earlier commit IDs in the studies and verification records refer to local development history. Those version labels do not imply publication on any registry.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Earlier `1.x` coverage milestones are recorded in [docs/coverage.md](docs/coverage.md).

## [Unreleased]

### 2.1.0 candidate

- Corrected custom ByteLevel BPE counts and offsets after zero-width regex matches. Standalone word and boundary rules now follow Hugging Face’s Oniguruma behavior for fractions, superscripts and join controls.
- Fixed the position of the dummy whitespace marker in suffix-mode SentencePiece BPE models. The portable loader now rejects overflowing protobuf fields and reports unsupported `UNUSED` pieces in BPE models. See [custom tokenizer options](docs/application.md#bring-your-own-tokenizer).
- Fixed extra spaces in PDF text split across adjacent drawing commands. Preserved explicit spaces, line breaks and inline text replacements. Added offline decoding of five Adobe character collections for Chinese, Japanese and Korean PDFs.
- Fixed undercounting in custom Hugging Face tokenizers when one added token absorbs whitespace that starts another. Token spans preserve the original offsets even when they overlap.
- Fixed incorrect counts and embedding context decisions on long Unigram inputs containing a word and an identical suffix. Preserved the first piece after a control token in Metaspace BPE, including streamed, chunked and parallel inputs.
- Fixed overlapping chunks that could repeat the same end position on whitespace or when retokenizing a suffix. Plain text, token spans and indexed boundaries now use the same rule for choosing the next chunk.
- Prevented an earlier recount from restoring a cleared document or overwriting a newer revision on the same counter.
- Restored the Rust build with `--no-default-features --features ffi,native-spm` and added it to release verification.

- Measured [text history estimates](docs/studies/user-messages.md#text-history-estimates) for 126 checkpoint IDs. Detailed counts flag ignored instructions. The trimmer checks whether dropping a turn changes the template.
- Improved [Claude document, citation and parallel tool estimates](docs/studies/claude-messages.md). Detailed results flag unsupported citation histories. Fixed mixed-layout PDF extraction and image accounting after tool results in OpenAI requests. Responses can estimate [partial images and diagrams](docs/studies/direct-preflights.md#figures-on-a-page).
- Rust callers constructing `ResponsesPart::InputFile` must now set `detail`. Use `Detail::Auto` for the previous default. JSON callers can omit the field. [Native requests](docs/application.md) preserve explicit PDF detail.
- Chat now rejects a non-null message-level `thinking` field that could silently disappear from an exact count. Use `reasoning_content` for an assistant trace. See [structured requests](docs/application.md#structured-requests).
- Corrected video accounting for Qwen checkpoints and embedding inputs, validation of Gemini metadata and template handling for LFM and Ergo. Fixed BPE handling of unmatched text. Accelerated some digit-heavy workloads, history trims and Python counter operations.
- Added [direct count-only probes](docs/live-verification.md) and [paired results](docs/studies/direct-preflights.md). Verification reports now separate full local tokenization, hosted request estimates and sampled counts. The crate archive includes nested Rust test modules.

- Improved [direct Chat and Responses](docs/studies/openai-requests.md) estimates for text, functions, schemas and computer declarations. Fixed image grid thresholds, CLI routing of multipart text and preservation of gateway aliases in batch envelopes. Mixed input formats now fail before context can be lost.
- Counted [Claude tool histories](docs/studies/claude-tool-history.md) and completed reasoning more accurately. Corrected trimming when dropping messages brings earlier reasoning back into context. Native profiles decode attachments once.
- Added [Gemini resolution estimates](docs/studies/gemini-media.md), per-part overrides, tool-result media and both Gemini 3.5 Transcribe preview IDs. Gemini accepts URL-safe ProtoJSON bytes. Its tiled and resolution processors also read uncompressed AIFF and single-stream Ogg Vorbis. Timed video counts preserve nanosecond offsets.
- Fixed profile attribution for adjacent text and media on Qwen, GLM, DeepSeek, Ergo and LFM. [Qwen checkpoint images](docs/multimodal.md#qwen-checkpoint-images) keep the correct text boundaries. Nemotron embedding requests can retain an image when removing the entire caption is the only way to fit.
- Added [offline request regressions](docs/live-verification.md#complex-request-regressions), independent media arithmetic checks and cross-language fixtures for request breakdowns, cache prefixes and unsupported inputs. Detailed OpenAI PDF counts warn about the fixed page allowance.
- Updated [Claude Messages estimates](docs/studies/claude-messages.md) for split text, tools, thinking, structured output and single images. Fixed history trimming and cache prefixes. Remote thread continuations and deferred tools now return an error. The detailed result warns about omitted citation costs.
- Fixed rare image resize ties and PDF counts on pages with no selectable text. A mixed document now flags pages with no extractable text.

- Counted Claude tool input examples and Gemini text schemas under `generationConfig.responseFormat`. Corrected a one-token overestimate for [seven direct Responses IDs](docs/studies/route-framing.md#direct-single-user-responses) on plain single-user inputs.
- Fixed custom rates for aliases and dated models in counters, streams and comparisons. Comparison rows include `requested_model` when it differs from the canonical ID. A counter opened for an unrecognized snapshot rejects requests for another unrecognized date.
- Expanded the [catalog](docs/models.md) with Korean models, IBM Granite, AllenAI Olmo and Molmo, Snowflake Arctic, K2 Horizon and multilingual retrieval models. Added explicit Harmony control tokens for GPT-OSS 20B and 120B.
- Added EmbeddingGemma 2, both sizes of Perplexity v2 Late and Context, OpenSearch Neural Embed v1 and NGA-KR's Korean retrieval model. Added configured text splitting for VultronRetrieverPrime v2 and ColQwen3.5 v4 and separate query and document counts for four Voyage rerankers.
- Added [default query–document pair counts](docs/application.md#reranking) for [rerankers](docs/models.md#rerankers) in Rust, the CLI and all bindings. Included raw, template and Unicode checks for [Korean inputs](docs/i18n/korean.md).
- Added [Microsoft and NVIDIA](docs/studies/microsoft-and-nvidia.md) checkpoint support for language models, embeddings, document parsing, speech and retrieval. Audio metadata now reports required sample rates where applicable.
- Added [Kanana 2 O](docs/multimodal.md#kanana-2-o) image and audio estimates, including attachment boundaries within one user turn. Kanana 2 V Decide supports raw decision input text only.
- Corrected BERT Unicode handling, Qwen3 and Qwen3-VL embedding limits, Gemma 4 conversation history, Gemma 4 and Llama 4 image accounting, Astra audio pricing and UTF-8 sampling limits.
- Added [single-user checkpoint templates](docs/studies/user-messages.md#checkpoint-specific-verification). Chat and Responses warn on unmodeled template settings. Rust callers constructing `ChatRequest` or `ResponsesRequest` with every field must add `template_options: Default::default()`.
- Structured requests include [automatic sequence markers](docs/multimodal.md#short-text-windows) for text embedding checkpoints. Raw counts are unchanged. Use the raw input budget with `text` and the processed budget with `count_request`.
- Canonical requests now reject unrecognized fields. CLI profiles and batches reject mixed request formats. Pass provider-specific JSON to the corresponding adapter. Gemini reports estimates for tool and response schemas.
- Corrected Claude tool prompts and structured output handling, preserved native request warnings in CLI profiles and batches, and stopped treating cache breakpoints as confirmed hits.
- Reduced normalization work on mostly ASCII documents, sped up WordPiece and Unigram, improved batch scheduling and allowed more safe streaming and parallel splits. See the [measured Python comparison](docs/benchmarks.md) for workload, environment and raw timing data.
- Corrected long-input splits in Cohere tokenizers, byte handling in Granite Embedding 97M Multilingual R2, and prompt formatting for Tencent Hy4, NeMo and Devstral Small 2.
- Added reviewed OpenRouter names. Gateway-qualified DeepSeek V4 routes retain the original checkpoints when native aliases move. Gemini embedding batches accept a transport ID, and Chat accepts the Gemma `reasoning` spelling.
- Added an opt-in [hosted verification tool](docs/live-verification.md) for planning, budgeting and replay, plus offline checks of public chat and embedding usage. Provider credentials remain outside the library and release tests.
- Hardened cache export and import, rejected unsupported managed Anthropic tools and corrected native argument checks. Set `TOCOLO_LIBRARY` or pass a library path when using the installed Ruby gem.

- Renamed the project from Lexcount to Tocolo before publication. See the [migration checklist](docs/migration.md) for package names, native symbols, cache settings and ignore files.
- Restored the native-only SentencePiece build and corrected counter-pool eviction when Gemini uses a fallback vocabulary.
- Added the missing TypeScript currency operation, verified every supported operation against the compiler and fixed cleanup of interrupted Node cache downloads.
- Extended regular-file checks to price sheets and explicit CLI inputs. Piped standard input remains supported.

- Added a separate JNA package for Java and Kotlin on JDK 17 and 21. JDK 22+ keeps the dependency-free FFM binding.
- Raised the package minimums to Python 3.11, Node 22 and Ruby 3.3. Consumers on older runtimes should upgrade before installing.
- Made C result slots safe for uninitialized storage, synchronized Python handle initialization and rejected non-regular file inputs before reading.
- Accelerated repeated edits on the DashScope SDK route for `qwen-max` with normalization and window-boundary checks.
- Added incremental raw text recounts in Rust, the CLI, WebAssembly and native bindings. The playground reuses unchanged regions when safe.
- Made PyO3 the default wheel on standard CPython for Linux and macOS. Kept a ctypes fallback. Python, Node and Ruby native declarations now share one generator.
- Fixed Go handle ownership across copies, prevented unsafe Ruby handle duplication and repaired the Node dependency lock.
- Added a read-only catalog review workflow and paired benchmarks for ARM64 and x86-64.
- Split the Pages engine and its two verified vocabulary tables into independently cacheable files.
- Reduced repeated BPE merges and Unicode scanning on long inputs. Short budget checks can stop before normalizing the rest of a Qwen Max prompt.
- Added OpenEmbed image and request accounting, A.X user turns and KURE-v3 query and passage formatting. Raw text counts stay separate.
- Bound publication checks to the tested crate and both WebAssembly archives.

- Added Java/Kotlin and .NET 10 bindings over the versioned native ABI, plus a shared installed-package matrix covering every JSON operation.
- Added 41 raw-text routes across the two development rounds, including 19 Korean checkpoints, 16 more embeddings and both official Solar tokenizers. Exact raw text requires the pinned file. Query prefixes and provider framing remain separate.
- Added explicit local tariffs and caller-provided currency conversion. Existing USD price sheets and result fields are unchanged.
- Added Python `Counter.text_tokens()`, generated the native declarations from the C header, and blocked copies of live Python handles. Use `scripts/package_native.py --only library` for a standalone runtime with a relocatable macOS install name.
- Expanded the browser playground and catalog with keyboard navigation and 13 runnable examples.
- Exported Python result types at runtime and reduced batch conversion overhead. Corrected snapshot metadata, Voyage video pairing and GLM small-image accounting.
- Accelerated UTF-8 validation of native text buffers, including large sampled prompts, while preserving error locations.
- Included public studies and measurement summaries in the Rust archive and added an unpacked documentation check.

- Pinned Unicode data for consistent downstream counts. A fresh Rust consumer now tests Qwen normalization and budget boundaries independently of the repository lockfile.
- Reduced parallel counting overhead for medium documents and sped up DashScope window selection on ASCII text. The tokenizer pool now keeps a single shared engine per loaded slot.
- Corrected Haiku 4.5 assistant prefill framing. Sparse inputs up to 1 MiB get a full local count when sampling finds zero tokens. Long MP3 clips without a frame index use more evenly spaced samples within the existing read budget.
- Updated the optional Rust Tokenizers integration to 0.23.2 and the Node binding to Koffi 3.5.0. Rust 1.91 remains the minimum.

- Cache cleanup preserves unrelated filenames and nonempty directories. Preview candidates with `cache prune --dry-run`, Python `dry_run=True` or Node `dryRun: true`.
- Sampling now accounts for tokens crossing a window and Claude's trailing whitespace rules. Disk and memory probes share the same MP3 duration estimator. Decimal and integer PDF spacing adjustments now agree.
- Gemini tool-result media contributes to counts. Trimming keeps parallel tool calls and their results together. Price overrides apply across catalog aliases.
- Node measures the underlying byte view and validates custom billing integers. Python validates and converts inputs before borrowing native handles.
- Verification distinguishes partial checks from release runs and can check a receipt against the current commit. Added a browser regression test for the packaged playground.
- Raised the minimum `serde_json` dependency to 1.0.157, including the lockfile for the Kani harness.

## [2.0.0] - 2026-12-10

### Breaking Changes & Migration from 1.x

- **Versioned C ABI (`lexcount_v2_*`) & Go Module Path (`v2`)**: Native C symbols were renamed from `lexcount_*` to `lexcount_v2_*` (with `lexcount_v2_abi_version() == 2` verification), and the Go module path bumped to `github.com/lexcount/lexcount/bindings/go/v2`.
- **Wider `u64` Count/Byte Fields & `#[non_exhaustive]` API Freeze**: Core count/limit/byte struct fields were widened from `usize` to `u64` for 32-bit/WASM parity, extensible public enums/structs are now `#[non_exhaustive]`, and library enums no longer derive `clap::ValueEnum`.
- **MSRV & Packaging Tooling**: Minimum supported Rust version is `1.91` (`rust-version = "1.91"`), and build/packaging scripts (`scripts/package_wasm.py`) require Python 3.11+ (`tomllib`).
- **Honest `SpecialTokens::AllowAll` Enforcement**: Backends without an explicit special-token table (`CustomFormat::Tiktoken`, Claude DFAs, `GrokWords`, `Inkling`, `Qwen4` without controls, `Kimi-K3`) now return `Error::Unsupported` under `SpecialTokens::AllowAll` instead of silently returning ordinary counts.

### Added

- **Pure-Rust `tokenizer.json` Engines (Zero CMake / Zero C++)**: Implemented four native pure-Rust backends (`HfBpe`, `HfMetaspaceBpe`, `WordPiece`, `HfUnigram`) covering all 160 pinned `tokenizer.json` artifacts with count parity on the tested fixtures against Hugging Face `tokenizers` (retained as an opt-in `hf-tokenizers` verification feature), alongside portable protobuf-driven SentencePiece.
- **Sampling and context checks**. Added `estimate_sampled`, `estimate_file_sampled` and `lexcount count-dir --sampled` for large inputs. The nominal sampling interval describes local variation. `check_context_sampled` uses a proven bound or a full count. Statistical decisions require an explicit opt-in.
- **Exact UTF-8 Byte Spans & Single-Pass Planning**: Added `token_spans` (exact byte ranges across BPE, Metaspace BPE, SentencePiece, and Gemini 4), O(N) span-backed `chunk_with`, incremental `truncate`, O(1)-short-circuited `fits`, tool-pair-safe `trim_request`, and `StreamCounter` (`push`, `push_bytes`, `reset`, `snapshot`, `estimate_cost_with_input`) with expanded O(N) flush seams.
- **Unified Structured Request Engine, Prompt Caching & Profiling**: Added canonical `Request` / `RequestCount` itemized breakdowns, OpenAI Chat/Responses, Anthropic Messages (with `cache_control` prefix tracking), Google Gemini `generateContent`, and 120 verified single-user & open-weight chat templates, plus `profile_request`, `compare_text`, `compare_request`, and batch request planning.
- **Special-Token Control**: Added `SpecialTokens::{Default, OrdinaryOnly, AllowAll}` (`text_with_special` / CLI `--special`) across Rust, CLI, FFI, Python, Node/TS, Ruby, and WASM.
- **Unified Versioned C ABI (`lexcount_v2_*`) & 10 Targets**: Added first-class bindings over [bindings/include/lexcount.h](bindings/include/tocolo.h) for Rust, Python (`py.typed` + `.pyi` + stdlib `lexcount.cache`), Node.js / TypeScript (`koffi` + `.d.ts` + `lexcount-native/cache`), C, C++17 (header-only RAII), Swift (SwiftPM), Ruby (`fiddle` gem), Go (cgo `v2` module), WebAssembly (`wasm` + `wasm-slim`), and CLI—including full streaming (`push_bytes`, `reset`, `cost_with_input`) and pool (`len`, `preload`, `evict`, `clear`) parity.
- **Catalog & Multimodal Expansion**: Expanded the catalog to **455 model IDs** and **185 SHA-256-pinned artifacts**, including **155 image**, **98 audio** (pure-Rust WAV/FLAC/OGG-Opus/MP3 probing with opt-in resampling), **73 PDF** (with scanned-PDF warnings), and **247 priced** (42 long-context tiered) profiles.
- **CLI Ergonomics & Offline Air-Gapped Cache**: Added `lexcount cache` (`status`, `install`, `install-provider`, `verify`, `prune`, `bundle`, `import`), OS default cache discovery (`--cache` / `LEXCOUNT_CACHE`), `-q`/`--raw`, `info`, `fits`, `truncate`, `chunk`, `--file`, `count-dir`, `batch-jsonl`, and auto-detected `profile` formats.
- **Documentation, i18n & Interactive Playground**: Added 6-language README translations (English, Chinese, Japanese, Spanish, French, Korean), dark/light SVG architecture and benchmark charts, `llms.txt`, `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, `.github/` issue/PR templates and Dependabot, and a zero-framework GitHub Pages showcase & live WASM playground in `site/`.

### Changed

- **Core-Adaptive Multi-GB/s Exact Throughput**: Added oversubscribed core-adaptive intra-document parallelism across all 16 backend families and zero-copy raw-space indexing in Metaspace BPE and SentencePiece (up to **6.9 GB/s** on 16 MB inputs; **2.5×–42×** single-core and **30×–286×** multi-core faster than Hugging Face `tokenizers` `encode_fast`).
- **O(N log N) Long-Piece BPE Merging**: Upgraded `CoreBPE` merging on pieces >128 bytes from quadratic to a priority-queue + doubly-linked list to prevent stalls on repetitive or base64 inputs.
- **Zero-Dependency Runtime Audio Parsing**: Replaced `hound` in the runtime dependency tree with a pure-Rust single-pass WAV parser (`WAVE_FORMAT_EXTENSIBLE`, odd chunk padding, streamed sizes).
- **Crate Hygiene, SemVer & MSRV**: Enforced `#![warn(missing_docs)]` (zero warnings under `RUSTDOCFLAGS="-D warnings"`), marked extensible public enums/structs `#[non_exhaustive]`, standardized count/byte fields on `u64`, removed `clap` derive coupling from library enums, declared verified MSRV `rust-version = "1.91"`, set `[profile.wasm-release] strip = "none"` for clean `wasm-bindgen` feature detection, removed duplicate `unicode-properties`, and updated yanked `serde` (`1.0.229` → `1.0.230`) in `Cargo.lock`.

### Fixed

- Fixed UTF-8 char-boundary slicing in non-ASCII model-ID resolution and `decode_data_uri`, regex replacement expansion bombs, `u32::MAX` vocab-ID sentinels, SentencePiece `Unknown`/`Control`/`UserDefined` piece-table classification, `chunk_with` 1024-byte snap/overlap/CRLF invariants, stratified sampling weighting & bimodal/expanding-normalizer bounds, `PriceSheet::merge` alias shadowing & dated-snapshot isolation, Gemini/Anthropic/OpenAI/open-weight request-adapter & `profile_request`/`trim_request` parity, cross-gateway catalog prefix routing, `.gitignore` globbing, CLI `cost --batch` / `profile` / `batch-jsonl` edge cases, and cross-binding handle lifecycle/parity/safety (Ruby 39/39 `Counter` parity & RW concurrency, Node 20/22 `Symbol.dispose` fallback, WASM optional TypeScript params + `wavBytesJson`, Python/Node bare-string guards, C++17 overflow/surrogate guards, Swift `shim.h` `uint8_t`, and `allow_nan=False`).
- Optimized short-string latency and concurrency across engines: gated Claude DFA 24 KiB stack cache behind `len >= 2048` (3× faster short strings), stack-allocated short-piece BPE/SPM span paths, eliminated self-nested Rayon across `HfBpe`/`Kimi`/`Gemini4`, added lock-free `OnceLock` warm hits in `CounterPool`, sharded streaming `memoized_count`, single-pass `tokenizer.json` dispatch, $O(N \log N)$ max-segment-tree `BatchPlanner` FFD, and direct typed `token_spans` serialization in FFI/CLI.
- Hardened MP3 (`Xing`/`VBRI` CRC-16, ID3v2.4 footers, JPEG APP2 rejection), FLAC, OGG/Opus, PDF, and video parsers with randomized invariant and binary-parser fuzz tests.
- Fixed packaging & CI workflows (Python 3.11+ `package_wasm.py`, `MACOSX_DEPLOYMENT_TARGET` & dev-dep-free `THIRD_PARTY.txt`, portable manylinux Node `.so`, dynamic `wasm-bindgen-cli` version matching, scoped CI permissions, Windows `os.O_BINARY` artifact imports) and documentation/catalog/site UX drift across quickstarts, `llms.txt`, `NOTICE`, `site/`, and live catalog capability counts.

### Security

- Hardened offline cache provisioning and runtime artifact loading with `O_NOFOLLOW`/`fstat` symlink rejection, bounded reads, HTTPS-only redirect validation, atomic writes, `HF_TOKEN` control-char validation, and strict SHA-256 + byte-length verification before parsing.

---

[Measurement results](docs/verification.md) · [Earlier releases and coverage history](docs/coverage.md) · [Feature guide](docs/application.md)
