# LexCount 2.0.0 — Technical Review & Implementation Plan for GPT-6 Astra

**Baseline Reviewed:** `v1.33.0` (`HEAD f5a226a`)  
**Codebase Footprint:** ~6,517 LOC Rust (`src/`), 2,274 LOC tests (`tests/`), 424 cataloged models, 167 pinned artifacts (90 unique SHA-256s, 1.17 GB total), C ABI + Python/Node bindings + CLI.  
**Target Release:** Clean-cut **`2.0.0`** (breaking `v1` public enums, Cargo defaults, `Model` schema, and C ABI where needed for long-term clarity; version numbers may be reset prior to public publication).

---

## Executive Summary

LexCount has an **exceptionally strong, disciplined, empirically verified foundation**. Its honesty about counting fidelity (`Quality::{Exact, Formula, Estimate}`), SHA-256 artifact pinning, zero-network core counting path, custom tokenizer reconstructions (Claude DFA, Gemini 4 SentencePiece rules, Inkling H200K backtracking BPE, Kimi/DashScope chunking), and reproducible validation evidence are genuinely best-in-class.

However, reviewing `v1.0.0` → `v1.33.0` shows that over the last ~30 releases, LexCount entered a **"long-tail coverage treadmill"** — adding increasingly niche speech codecs and one-off single-user prompt-frame studies (generating 55+ verification scripts and 2.2 MB of JSON result dumps in `docs/`), while the **core product capabilities needed for real-world request batching, cost monitoring, context-window enforcement, multi-turn/agentic payloads, and pure-Rust/WASM portability barely evolved since v1.0.0.**

For **`2.0.0`**, pause further one-off speech-codec additions and execute five high-leverage phases:
1. **Pure-Rust Portability, WASM, Cargo Features, Shared Pooling & Fast `v2` FFI** (eliminate CMake/C++ `sentencepiece`, unlock `wasm32-unknown-unknown`, add shared `CounterPool`, data-driven media rules, and zero-JSON/batch FFI).
2. **Structured Request, Multi-Turn Chat & Tool Accounting** (multi-turn messages, system prompts, tool/function schemas, multimodal content parts, and OpenAI/Anthropic/Gemini JSON adapters).
3. **Context-Window Limits, Batching, Text Shaping & Overridable Cost Analysis** (model context/output limits, pre-flight overflow checks, `fits()`/`truncate()`/`chunk()`/`BatchPlanner`, streaming delta estimator, and runtime-overridable `PriceSheet` cost estimation).
4. **Universal Offline Ergonomics, Extensibility & Multimodal Completeness** (alias/prefix resolution, runtime custom tokenizer loading, built-in `lexcount cache` provisioning & air-gapped bundles, in-memory media buffers, compressed audio duration probing, missing vision/PDF/video formulas).
5. **Cross-Platform Packaging, CI Hardening & Repo Cleanliness** (verified Linux/Windows CI, `manylinux` wheels, npm `optionalDependencies` distribution, consolidated `eval/` harness, and rewritten `README.md` + `CHANGELOG.md`).

---

## 1. What Is Going Well

1. **Rock-Solid Core Contract & Epistemic Honesty**
   - Every count reports `{ tokens, quality: exact | formula | estimate, method }` (`src/lib.rs:60-74`). Callers can enforce `Options { exact_text: true, .. }` to fail fast rather than silently accepting proxies.
   - Corrupt or tampered cached artifacts *always* return `Error::Artifact` and never degrade silently (`src/lib.rs:114-122`, verified in `tests/counts.rs:117-120`).
   - Zero network calls, API keys, or model-weight loads on the counting path (`docs/architecture.md:7`).

2. **Impressive Tokenizer Depth & Fidelity**
   - Supports 8 external tokenizer formats (`hf_json`, `tiktoken`, `tekken`, `sentencepiece`, `gemini4_spm_v1`, `canary_salm`, `tml_h200k`, `xai_tok`) plus bundled `o200k_base`, `cl100k_base`, and DFA-backed Claude counters (`src/claude/model.rs`, `src/claude_legacy/mod.rs`).
   - Accurately models subtle provider quirks: Kimi's 400k-scalar / 25k-run chunking and reserved controls (`src/ranked.rs:90-165`), DashScope NFC + 100k newline-led windows (`src/ranked.rs:167-214`), Inkling H200K backtracking BPE (`src/inkling.rs`), Claude `antml:` XML namespace stripping (`src/claude/mod.rs:31-40`), and Gemini 4 CRLF/`▁`/camelCase rules (`src/gemini4.rs:6-44`).

3. **Content-Addressed Deduplication & Provenance**
   - 167 artifact entries deduplicate down to 90 unique SHA-256 files in `data/artifacts.json`, each pinned by commit hash, byte length, SHA-256, and license identifier.
   - Exemplary license/attribution hygiene across `NOTICE`, `docs/licenses/`, and automated notice bundling in `scripts/package_native.py:27-52`.

4. **Compact Core Codebase & Fast Release Tests**
   - ~6.5k LOC Rust, passes `cargo clippy --all-targets -- -D warnings` with zero warnings, and runs all 69 offline release tests in **~1.1 seconds**.
   - Unified C ABI (`bindings/include/lexcount.h`) with `catch_unwind` panic guards (`src/ffi.rs:93-96`) drives both Python and Node bindings.

5. **Conservative Workload Calibration**
   - `src/calibration.rs` binds empirical scaling profiles to `(model, method)`, forbids calibrating exact backends, and rounds up with `u128` overflow safety.

---

## 2. What Is Not Going Well / Needs Improvement

### A. Build Portability, WASM & Dependency Bloat
1. **Mandatory CMake + C++ Toolchain for 6 SentencePiece Files:** `Cargo.toml:53` unconditionally pulls `sentencepiece = "=0.14.0"` (static C++ build via CMake) to serve just 6 of 167 artifacts. This breaks pure-Rust builds, complicates cross-compilation, links `libc++.1.dylib`, inflates `liblexcount.dylib` to **14 MB**, and blocks `wasm32-unknown-unknown` completely.
2. **Zero Cargo Feature Flags:** `Cargo.toml:34-56` compiles `clap` (with derive proc-macros), `lopdf`, `hound`, and `imagesize` unconditionally for every library consumer.
3. **Slow Debug Tests & Unoptimized Release Profile:** Running `cargo test --locked --offline` in debug mode stalls for **>30 seconds** on unoptimized unit tests (`claude` / `ruzstd`), while `--release` takes 1.1s. There is no `[profile.dev.package.*]` or `[profile.release]` (`lto`, `strip`) tuning.

### B. Functional Gaps for Batching, Context Limits & Cost Monitoring
4. **Single-String / Single-User Ceiling:** `src/message.rs:60-173` only counts a single text-only user string. There is no multi-turn conversation counting, no system prompt accounting, no JSON tool/function schema accounting, no tool call/result handling, no structured output schema accounting, and no combined multimodal request counting.
5. **No Context-Window Limits or Cost Analysis:** `Model` (`src/catalog.rs:49-63`) does not expose `context_window`, `max_input_tokens`, or `max_output_tokens`, and there is no user-overridable pricing/cost estimation layer — even though `models.dev` (already ingested by `scripts/build_catalog.py`) carries both.
6. **No Batching, Budgeting, Truncation, or Chunking Primitives:** Missing `text_batch`, early-exit `fits()`, UTF-8-safe `truncate()`, overlapping `chunk()`, streaming delta accumulation, and `BatchPlanner` bin-packing.
7. **Lopsided Multimodal Coverage & Buffer/Path Asymmetry:**
   - Vision covers only 71/424 models (missing Gemini 2.5/3/4, Qwen-VL / Qwen3-VL / Qwen3.5-VL, Llama 4 Vision, Gemma 3/4 Vision, DeepSeek-VL, GLM-V, Grok Vision).
   - PDF covers only 24/424 models (missing OpenAI native PDF, Gemini 3/4 PDF, scanned-PDF detection warning).
   - Video has zero support.
   - Audio accepts only WAV files (no MP3/FLAC/OGG/Opus/M4A/WebM duration probing) and hard-errors on non-native sample rates without an opt-in resample-equivalent mode.
   - Rust has `image_file(path)` and `wav_file(path)` (no `*_bytes`) but `pdf(&[u8])` (no `pdf_file`); FFI has `*_file` only (no bytes), and Python/Node forgot to expose `image_file()` / `imageFile()` helper methods.

### C. Runtime Performance, Memory & Concurrency
8. **No Shared Tokenizer Pool:** Calling `Counter::new` for models sharing an artifact SHA-256 re-reads, re-hashes, and duplicates the entire ~15–35 MB tokenizer graph in RAM.
9. **JSON Overhead on Every FFI Call:** Even `lexcount_v1_text` (`src/ffi.rs:157-179`) builds a `serde_json::Value`, serializes JSON, allocates a `CString`, parses JSON in Python/Node, and frees the pointer on every call.
10. **Python Lock Serialization & Node Load Overhead:** `bindings/python/lexcount/__init__.py:26-79` wraps every `text()`/`count()` in an exclusive `RLock`, serializing concurrent threads even though Rust `Counter` is read-only and `ctypes` releases the GIL. `bindings/node/index.js:16-21` calls `koffi.load` inside every `new Counter(...)`. Neither binding exposes `models()` / `model_info()`, and there is no compile-time `Send + Sync` assertion on `Counter`.

### D. Ergonomics, Extensibility & Repo Hygiene
11. **Exact-Only ID Matching & Zero Runtime Extensibility:** Exact case-sensitive lookups fail on provider-prefixed IDs (`openai/gpt-4o`, `us.anthropic.claude-...`), inconsistent catalog provider names (`alibaba` vs `Qwen`, `mistral` vs `mistralai`, `zai` vs `zai-org`, `deepseek` vs `deepseek-ai`, `minimax` vs `MiniMaxAI`, `meta` vs `meta-llama`), and new dated snapshots. Users cannot load an arbitrary local `tokenizer.json`/`.model`/`.tiktoken` or inject a custom model overlay at runtime.
12. **No Built-In Artifact Provisioning for Consumers:** `scripts/fetch_tokenizer.py` (shelling out to `curl`) does not ship inside the Rust CLI, Python wheel, or npm package. Users have no built-in way to fetch, verify, inspect, or bundle the 1.17 GB of external artifacts for air-gapped deployments.
13. **Enum Sprawl, `.crate` Bloat & Packaging Gaps:** Rules are fragmented across 70+ hardcoded Rust enum variants, hardcoded Python maps in `scripts/build_catalog.py`, and 4 JSON files; `Cargo.toml` packages `/docs/**` (2.2 MB) and `/scripts/*.py` (968 KB, 59 scripts, 9 Ruff findings) into `.crate`; `README.md` reads like a chronological changelog; Linux/Windows builds remain unverified; Linux wheels aren't `manylinux`; Python lacks `py.typed`/`.pyi` stubs; macOS `liblexcount.dylib` embeds an absolute build-path `LC_ID_DYLIB`; npm lacks cross-platform `optionalDependencies`.

---

## 3. Phased Implementation Plan for LexCount `2.0.0`

**Directives for GPT-6 Astra:**
- Target a **clean-cut `2.0.0` architecture** — break `v1` public enums, Cargo defaults, `Model` schema, and the C ABI (`lexcount_v2_*`) cleanly rather than accumulating legacy shims.
- **Pause one-off speech-codec / long-tail model additions** until Phases 1–4 are complete.
- Preserve LexCount's core invariants throughout: **zero network calls on the counting path**, **explicit `Quality::{Exact, Formula, Estimate}` honesty**, **strict SHA-256 verification on artifacts**, and **deterministic offline tests**.

---

### Phase 1 (P0) — Pure-Rust Portability, WASM, Core Refactor & Fast `v2` FFI
**Goal:** Establish a 100% pure-Rust, WASM-capable, low-overhead `2.0.0` foundation with clean feature gates, shared memory pooling, data-driven rules, and fast native bindings.

1. **Replace C++ `sentencepiece` with Pure-Rust SentencePiece (`src/spm.rs`)**
   - Remove the `sentencepiece = "=0.14.0"` C++ dependency (eliminating CMake + C++17 compiler requirements and `libc++.1.dylib`).
   - Implement a pure-Rust SentencePiece `.model` loader & encoder:
     - Minimal protobuf wire decoder for `ModelProto` (`pieces`, `trainer_spec`, `normalizer_spec` — `precompiled_charsmap` double-array trie normalization, `add_dummy_prefix`, `remove_extra_whitespaces`, `byte_fallback`, `split_digits`, `split_by_unicode_script`, `split_by_whitespace`).
     - Exact **Unigram Viterbi** segmentation AND **SentencePiece BPE** priority-merge segmentation (covering Gemma 2, Gemma 3, Gemini 4 reconstructed SPM, Mistral v1 Embed, and any custom `.model` files).
   - **Parity Gate:** Must achieve **100% exact token-count match** against all 6 currently pinned SentencePiece artifacts (including `gemini4_spm_v1`) on all 137 common prompts, all edge-case fixtures, and `tests/fixtures/vectors.json`.

2. **Cargo Feature Flags, WASM Target & Profile Tuning (`Cargo.toml`, `src/wasm.rs`)**
   - Restructure `[features]` cleanly for `2.0.0`:
     - `default = ["fs", "pdf", "image", "audio", "claude"]`
     - `cli = ["fs", "dep:clap"]` with `[[bin]] name = "lexcount" required-features = ["cli"]` (library consumers never compile `clap`).
     - `fs` (directory artifact caching, `image_file`, `audio_file`, `pdf_file`).
     - `pdf = ["dep:lopdf"]`, `image = ["dep:imagesize"]`, `audio = ["dep:hound", ...]`, `claude = ["dep:ruzstd", ...]`.
     - `parallel = ["dep:rayon"]` for multi-threaded Rust batch counting.
     - `ffi` (gates `cdylib` C ABI exports).
     - `fetch` (opt-in CLI/library artifact downloader — never in `default`).
     - `wasm = ["dep:wasm-bindgen", "dep:serde-wasm-bindgen"]` (pure-Rust, no `fs`, no C++).
   - Add `wasm32-unknown-unknown` support + CI build check (`cargo check --target wasm32-unknown-unknown --no-default-features --features "image,audio,claude"` and `wasm-bindgen` smoke test) exposing `Counter` from in-memory tokenizer bytes.
   - Add `[profile.dev.package.ruzstd] opt-level = 3` and keep exhaustive 1.1M-scalar Unicode unit scans behind `#[ignore]` or fast release sweeps so `cargo test --locked --offline` runs in **<5s in debug mode**.
   - Add `[profile.release] lto = "thin"`, `strip = "symbols"`, `codegen-units = 1` (verify binary size reduction).
   - Trim `Cargo.toml` `include`: exclude `/docs/**` and `/scripts/**` from the published `.crate`.

3. **Data-Driven Media & Template Rules (`src/media.rs`, `src/audio.rs`, `src/message.rs`, `data/`)**
   - Replace the 32 hardcoded `AudioMethod` variants, 16 `Vision` variants, and hardcoded Python tables in `scripts/build_catalog.py` with compact, declarative rule schemas in `data/media_rules.json` (e.g., `LinearRate`, `FixedStride`, `PaddedWindow`, `TiledVision`, `PatchedVision`, plus named custom hooks only for truly bespoke formulas like `qwen3_asr` or `claude_28px_binary_search`).
   - Unify provider/model metadata generation so `data/` is the single source of truth rather than duplicating tables in Python and Rust.

4. **Shared `CounterPool` & Verified Concurrency (`src/pool.rs`, `src/lib.rs`)**
   - Introduce `CounterPool` (and `Counter::with_pool`) storing `RwLock<HashMap<EngineKey, Arc<Engine>>>` keyed by `(format, chunking, sha256)` so multiple models or threads sharing a tokenizer file load and retain it once in RAM.
   - Add compile-time `const _: fn() = || { fn assert_send_sync<T: Send + Sync>() {} assert_send_sync::<Counter>(); assert_send_sync::<CounterPool>(); };` and a multi-threaded Rust stress test across all engine variants.

5. **Fast `v2` C ABI & Upgraded Python / Node Bindings (`src/ffi.rs`, `bindings/`)**
   - Define a clean `lexcount_v2_*` C ABI (`bindings/include/lexcount.h`):
     - `lexcount_v2_open`, `lexcount_v2_close`, `lexcount_v2_free`
     - `lexcount_v2_text_fast(handle, utf8, len, *mut u64 out_tokens, *mut u8 out_quality) -> *mut c_char` (zero JSON allocation on success!).
     - `lexcount_v2_text_batch(handle, ptrs, lens, count, *mut u64 out_tokens) -> *mut c_char` (single FFI crossing for N strings).
     - `lexcount_v2_count(handle, json_req) -> *mut c_char` + binary buffer entry points (`lexcount_v2_image_bytes`, `lexcount_v2_audio_bytes`, `lexcount_v2_pdf_bytes`).
     - `lexcount_v2_models() -> *mut c_char`, `lexcount_v2_model_info(id) -> *mut c_char`.
   - **Python (`bindings/python`):** Replace exclusive `RLock` with a lock-free/atomic in-flight counter + close guard so multi-threaded Python scales across cores with GIL released; expose `text_batch`, `image_file`, `image_bytes`, `pdf_bytes`, `models()`, `model_info()`; add `py.typed` and `__init__.pyi` stubs.
   - **Node/TS (`bindings/node`):** Cache `koffi.load(library)` and bound symbols per library path; expose `textBatch`, `imageFile`, `imageBytes`, `pdfBytes`, `models()`, `modelInfo()`, and `[Symbol.dispose]()`.

**Phase 1 Exit Criteria:** Zero C++/CMake dependencies; `wasm32-unknown-unknown` builds cleanly; 100% parity on all 6 SentencePiece artifacts; `cargo test --offline` finishes in <5s debug / <2s release; 4-thread Python concurrency scales near-linearly; 10k-string batch FFI is ≥5× faster than per-call JSON.

---

### Phase 2 (P0) — Structured Requests, Multi-Turn Chat & Tool Accounting
**Goal:** Count complete, real-world LLM API requests (multi-turn conversations, system prompts, tools, structured outputs, and mixed media), not just isolated strings.

1. **Canonical `Request` IR & Detailed Breakdown (`src/request.rs`)**
   - Define `Request`:
     - `system: Option<Vec<ContentPart>>`
     - `messages: Vec<Message>` (`Role::{System, Developer, User, Assistant, Tool}`, optional `name`, `content: Vec<ContentPart>`, `tool_calls: Vec<ToolCall>`, `tool_call_id: Option<String>`)
     - `tools: Vec<ToolDefinition>` (`name`, `description`, `parameters: serde_json::Value`)
     - `tool_choice: Option<ToolChoice>`
     - `response_format: Option<serde_json::Value>`
     - `ContentPart::{Text(String), Image { width, height, detail }, ImageBytes(Vec<u8>), Audio { frames, sample_rate }, AudioBytes(Vec<u8>), PdfBytes(Vec<u8>), Video { duration_ms, fps, width, height, detail }}`
   - Return `RequestCount`:
     - `total: u64`, `quality: Quality`, `method: String`
     - `breakdown: CountBreakdown { text, framing, tools, response_format, images, audio, pdf, video }`
     - `warnings: Vec<String>` (e.g., scanned PDF with 0 extracted characters, fallback proxy used for one part).
   - Implement verified multi-turn + tool accounting across major provider families:
     1. **OpenAI Chat Completions & Responses:** message role/name overhead + function/tool JSON-Schema-to-TypeScript serialization overhead (verified against OpenAI cookbook & recorded usage).
     2. **Anthropic Messages:** system + multi-turn + `tools` + `tool_use` / `tool_result` + thinking/document/image blocks (verified against recorded Anthropic `count_tokens` fixtures).
     3. **Google Gemini `generateContent` / Vertex:** `systemInstruction`, multi-turn `contents`, `functionDeclarations`, `functionCall` / `functionResponse`, media parts.
     4. **Open-Weight Chat Families (Qwen, DeepSeek, Llama 3/4, Mistral/Tekken, Kimi, GLM, Ergo):** generalize existing verified single-user templates in `src/message.rs` into full multi-turn + system + tool-definition templates verified against HF `apply_chat_template`.

2. **Zero-Glue Provider Payload Adapters (`src/adapters.rs`)**
   - Expose `Counter::count_openai_request(json)`, `Counter::count_anthropic_request(json)`, `Counter::count_gemini_request(json)` (plus `lexcount request --format openai|anthropic|gemini` in CLI and equivalent Python/Node/WASM methods).
   - Automatically inspect inline `data:image/...;base64,...` / `inlineData` headers to extract image dimensions / PDF bytes / audio headers without requiring the user to pre-parse their request JSON.

**Phase 2 Exit Criteria:** Golden multi-turn + tool + multimodal test suites match open checkpoints 100% and match recorded OpenAI / Anthropic / Gemini API usage within documented tight bounds, with accurate per-modality breakdowns and `Quality` labels.

---

### Phase 3 (P0) — Context-Window Limits, Batching, Text Shaping & Overridable Cost Analysis
**Goal:** Deliver the complete toolkit for request batching, RAG chunking, context-window guardrails, and offline cost monitoring.

1. **Model Context & Output Limits (`src/catalog.rs`, `data/models.json`)**
   - Extend `Model` with:
     ```rust
     pub struct ModelLimits {
         pub context_window: Option<u64>,
         pub max_input_tokens: Option<u64>,
         pub max_output_tokens: Option<u64>,
     }
     ```
   - Populate automatically from `models.dev` in `scripts/build_catalog.py` (with explicit overrides in `data/featured_models.json` and runtime override support).
   - Add `Counter::check_context(&self, input_tokens: u64, reserved_output_tokens: Option<u64>) -> Result<ContextCheck, Error>` returning `{ fits: bool, context_window: u64, input_tokens: u64, reserved_output: u64, remaining_tokens: u64, overflow_tokens: u64, utilization: f64 }` — plus `Counter::check_request(&self, req: &Request, max_output: Option<u64>)`.

2. **Token-Budget, Truncation, Chunking & Bin-Packing (`src/budget.rs`)**
   - `Counter::fits(&self, text: &str, max_tokens: u64) -> Result<bool, Error>` with O(1) byte-length lower/upper bound short-circuits to skip full tokenization on trivially fitting or trivially overflowing inputs.
   - `Counter::truncate(&self, text: &str, max_tokens: u64) -> Result<Truncated<'_>, Error>` returning valid UTF-8 prefix `&str`, exact token count, and `truncated: bool` (direct token-offset slicing where supported; UTF-8 char-boundary binary search otherwise).
   - `Counter::chunk(&self, text: &str, opts: ChunkOptions) -> Result<Vec<Chunk<'_>>, Error>` supporting `max_tokens`, `overlap_tokens`, and optional semantic boundary preferences (paragraph / line / sentence).
   - `BatchPlanner`: deterministic bin-packer for request batching that packs `(id, tokens, optional_cost)` items under configurable constraints: `max_tokens_per_batch`, `max_items_per_batch`, `max_cost_micros_per_batch`, and `per_batch_overhead_tokens` (supporting both order-preserving greedy packing and First-Fit Decreasing).

3. **User-Overridable Cost Analysis (`src/pricing.rs`, `data/pricing.json`)**
   - Ship a decoupled, explicitly dated pricing snapshot (`data/pricing.json`, e.g., `snapshot_date: "2026-12-06"`, sourced from `models.dev`) with a clean **user-overridable** API:
     - `PriceSheet::bundled()` (loads dated snapshot)
     - `PriceSheet::empty()` (strictly caller-supplied pricing only)
     - `PriceSheet::from_json(&str)` / `PriceSheet::from_file(path)`
     - `sheet.with_model(id, ModelPricing { ... })` / `sheet.merge(overlay)`
   - `ModelPricing` supports per-1M-token rates in exact integer microdollars (`u64` / `nanodollars` to prevent float rounding drift across millions of requests):
     - `input`, `output`, `cache_read`, `cache_write`
     - `batch_input`, `batch_output` (or batch discount multiplier)
     - `audio_input`, `audio_output`
     - Optional `long_context_threshold` + elevated tier rates (`long_input`, `long_output`)
   - `PriceSheet::estimate(&self, model_id: &str, usage: &Usage) -> Result<CostEstimate, Error>` returning itemized microdollar & USD breakdown (`input_cost`, `cached_input_cost`, `output_cost`, `total_microdollars`, `total_usd`, `pricing_source: Bundled(date) | Custom`, `tier_applied`).
   - Also expose `Counter::estimate_request_cost(&self, req: &Request, expected_output_tokens: u64, sheet: &PriceSheet)` and CLI `lexcount cost ...`.

4. **Incremental / Streaming Counter (`src/stream.rs`)**
   - Add `StreamCounter` for accumulating streamed SSE assistant chunks with a bounded boundary overlap window, enabling live output token counts, context-remaining telemetry, and real-time spend caps in O(N) instead of O(N²).

**Phase 3 Exit Criteria:** Property tests verify `truncate` always returns maximal valid UTF-8 with `tokens <= max_tokens`; `chunk` covers 100% of input with exact overlap; `BatchPlanner` never exceeds token/item/cost caps; `ContextCheck` accurately flags overflows including `reserved_output_tokens`; `PriceSheet` arithmetic has zero floating-point drift and custom overrides cleanly supersede bundled rates.

---

### Phase 4 (P1) — Universal Offline Ergonomics, Extensibility & Multimodal Completeness
**Goal:** Make LexCount truly universal — handling arbitrary model IDs, private/new tokenizers, air-gapped caches, and every major media format.

1. **Smart Alias Resolution & Runtime Custom Tokenizers (`src/registry.rs`, `src/catalog.rs`)**
   - Normalize catalog provider names (`organization` / `family` field) while keeping all existing IDs resolvable.
   - Add `ResolveMode::{Exact, Alias}` (default `Alias` in `2.0.0`, with `exact_id: true` option when strict matching is desired):
     - Strip routing prefixes (`openai/`, `anthropic/`, `google/`, `openrouter/`, `vertex/`, `bedrock/`, `us.`, `eu.`, `apac.`).
     - Case-insensitive match and fallback from unrecognized dated snapshots (`-YYYY-MM-DD`, `-YYYYMMDD`) to base model (recording `resolved_id` and downgrading `Quality::Exact` → `Quality::Estimate` on fallback).
   - Add runtime extensibility so users are never blocked on a LexCount release:
     - `Counter::from_tokenizer_bytes(format, bytes, spec)` & `Counter::from_tokenizer_file(path, spec)` supporting Hugging Face `tokenizer.json`, `.tiktoken`, `tekken.json`, and SentencePiece `.model`.
     - `Registry::with_overlay_json(&str)` for adding private fine-tunes, custom context windows, or newly released models at runtime.

2. **Built-In Offline Artifact Provisioning & Air-Gapped Bundles (`src/fetch.rs`, `src/main.rs`)**
   - Under the opt-in `fetch` feature (enabled in the `lexcount` CLI, excluded from core library default):
     - `lexcount cache status [--cache DIR]` — installed vs. missing artifacts, total size, corruption check.
     - `lexcount cache fetch <model|provider|@frontier|@all> [--cache DIR]` — verified HTTPS downloads with `HF_TOKEN` support for gated repos, SHA-256 verification, atomic installs, parallel fetches.
     - `lexcount cache verify [--cache DIR]` and `lexcount cache prune [--cache DIR]`.
     - `lexcount cache bundle <models...> -o bundle.tar.zst` + `lexcount cache import bundle.tar.zst` for effortless air-gapped server deployment.
   - Expose read-only `artifact_status(model, cache)` / `required_artifact(model)` in Rust, Python, Node, and WASM so applications can inspect asset readiness at startup.

3. **Multimodal Completeness (`src/media.rs`, `src/audio.rs`)**
   - **In-memory media APIs everywhere:** `image_bytes(&[u8], Detail)`, `audio_bytes(&[u8], AudioDirection, AudioOptions)`, `pdf_bytes(&[u8])`, plus `image_file`, `audio_file`, `pdf_file` (under `feature = "fs"`).
   - **Compressed audio header duration probing:** inspect duration & sample rate without full PCM decoding for **WAV, MP3, FLAC, OGG/Opus, M4A/MP4, and WebM** (via lightweight pure-Rust header parsing or `lofty`/`symphonia-metadata`).
   - **Opt-in audio resampling math:** `AudioOptions { allow_resample: bool }` computes resampled frame counts (`ceil(frames * target_sr / input_sr)`) instead of rejecting 44.1/48 kHz clips for 16/24 kHz models (marking resampled counts `Quality::Estimate` where boundary rounding applies).
   - **Missing Major Vision / PDF / Video Formulas:**
     - **Vision:** Gemini 2.5/3/4 tiling (258 tokens ≤384px; 768×768 tiles above), Qwen2.5-VL / Qwen3-VL / Qwen3.5-VL dynamic 28px patch grids, Llama 4 Vision tiles, Gemma 3/4 Vision, GLM-V.
     - **PDF:** OpenAI native PDF (text + page image), Gemini 3/4 PDF, plus a `scanned_pdf` warning when `extracted_text` is empty on non-empty pages.
     - **Video:** `Counter::video(duration_ms, fps, width, height, detail)` for Gemini, Qwen-Omni, and Kimi video models.

---

### Phase 5 (P2) — Production Packaging, Verified Multi-OS CI & Repo Cleanliness
**Goal:** Ship polished, verified, effortlessly installable artifacts across Rust, Python, Node/TS, and WASM on macOS, Linux, and Windows.

1. **Cross-Platform CI & Release Packaging**
   - Verify and enforce passing CI across `ubuntu-latest` (`x86_64` + `aarch64`), `macos-latest` (`arm64` + `x86_64`), `windows-latest` (`x64`), and `wasm32-unknown-unknown`.
   - **Python:** Build `manylinux_2_28` Linux wheels, universal/per-arch macOS wheels (fixing `LC_ID_DYLIB` via `install_name_tool -id @loader_path/liblexcount.dylib`), and Windows `win_amd64` wheels, all including `py.typed` and `.pyi` stubs.
   - **Node/TS:** Package as a cross-platform `lexcount` npm meta-package using standard `optionalDependencies` (`@lexcount/darwin-arm64`, `@lexcount/linux-x64-gnu`, `@lexcount/win32-x64-msvc`, etc.) plus a `lexcount/wasm` browser/edge entrypoint.
   - **Rust:** Verify `cargo publish --dry-run` produces a lean `.crate` (<2 MB) with zero C++ toolchain requirements.

2. **Repository, Docs & Eval Harness Cleanup**
   - Consolidate the 59 scripts in `scripts/` into a clean `eval/` package with one unified CLI entrypoint (`python3 -m eval ...`), fix the 9 existing Ruff warnings, and add `ruff check` to CI.
   - Move historical `docs/*-results.json` dumps (2.2 MB) into `eval/results/` (excluded from `.crate`).
   - Rewrite `README.md` as a concise, task-oriented developer guide (Quickstart → Structured Requests → Context Limits & Cost Estimation → Batching & Chunking → Offline Caching → Rust/Python/Node/WASM Bindings → Accuracy Contract) and move release notes into `CHANGELOG.md`.
   - Deduplicate shared Unicode normalization helpers between `src/claude/` and `src/claude_legacy/` where clean and safe (re-verifying all 48,809 Claude vocabulary probes).

---

## 4. Priority Summary Matrix

| Priority | Workstream | Effort | Impact | Phase |
| :---: | :--- | :---: | :---: | :---: |
| **P0** | Pure-Rust SentencePiece + `wasm32-unknown-unknown` target + Cargo feature flags | Medium | **Transformative** | Phase 1 |
| **P0** | Shared `CounterPool`, data-driven media rules, fast `v2` zero-JSON/batch FFI, Python concurrency fix | Medium | **High** | Phase 1 |
| **P0** | Structured `Request` (multi-turn, system, tools, multimodal) + OpenAI/Anthropic/Gemini JSON adapters | Medium–High | **Transformative** | Phase 2 |
| **P0** | Context-window limits (`ContextCheck`) + user-overridable `PriceSheet` cost estimation | Medium | **Transformative** | Phase 3 |
| **P0** | Batching, `fits()`, `truncate()`, `chunk()`, `BatchPlanner`, `StreamCounter` | Medium | **Transformative** | Phase 3 |
| **P1** | Alias resolution + runtime custom tokenizer loading (`from_tokenizer_bytes` / overlays) | Low–Medium | **High** | Phase 4 |
| **P1** | Built-in `lexcount cache` CLI (fetch/verify/prune/air-gapped bundle) + Python/Node catalog discovery | Medium | **High** | Phase 4 |
| **P1** | Multimodal completeness (in-memory bytes, MP3/FLAC/OGG/M4A headers, resample opt-in, Gemini/Qwen/Llama vision, OpenAI PDF, Video) | Medium | **Medium–High** | Phase 4 |
| **P2** | `manylinux` wheels, npm `optionalDependencies` + WASM package, verified Linux/Windows CI, `eval/` + `README.md` cleanup | Medium | **High (Distribution)** | Phase 5 |
