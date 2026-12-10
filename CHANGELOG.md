# Changelog

All notable changes to **Lexcount** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Earlier `1.x` coverage milestones are recorded in [docs/coverage.md](docs/coverage.md).

## [2.0.0] - 2026-12-09

### Added

- **Pure-Rust `tokenizer.json` Engines (Zero CMake / Zero C++)**: Implemented four native pure-Rust backends (`HfBpe`, `HfMetaspaceBpe`, `WordPiece`, `HfUnigram`) covering all 160 pinned `tokenizer.json` artifacts with 100% verified count parity against Hugging Face `tokenizers` (retained as an opt-in `hf-tokenizers` verification feature), alongside portable protobuf-driven SentencePiece.
- **Dual-Path `<1%` Stratified Sampling & `pread` Disk Counting**: Added `estimate_sampled`, `estimate_file_sampled` (safe random-access `pread`/`seek_read` in ~1 MB RAM), `check_context_sampled` (confidence-gated with automatic exact escalation near context limits), and `lexcount count-dir --sampled` across all 16 tokenizer families using a 32-byte context halo and Taylor-linearized 95% confidence bounds.
- **Exact UTF-8 Byte Spans & Single-Pass Planning**: Added `token_spans` (exact byte ranges across BPE, Metaspace BPE, SentencePiece, and Gemini 4), O(N) span-backed `chunk_with`, single-pass `truncate`, O(1)-short-circuited `fits`, tool-pair-safe `trim_request`, and `StreamCounter` (`push`, `push_bytes`, `reset`, `snapshot`, `estimate_cost_with_input`) with expanded O(N) flush seams.
- **Unified Structured Request Engine, Prompt Caching & Profiling**: Added canonical `Request` / `RequestCount` itemized breakdowns, OpenAI Chat/Responses, Anthropic Messages (with `cache_control` prefix tracking), Google Gemini `generateContent`, and 120 verified single-user & open-weight chat templates, plus `profile_request`, `compare_text`, `compare_request`, and batch request planning.
- **Special-Token Control**: Added `SpecialTokens::{Default, OrdinaryOnly, AllowAll}` (`text_with_special` / CLI `--special`) across Rust, CLI, FFI, Python, Node/TS, Ruby, and WASM.
- **Unified Versioned C ABI (`lexcount_v2_*`) & 10 Targets**: Added first-class bindings over [bindings/include/lexcount.h](bindings/include/lexcount.h) for Rust, Python (`py.typed` + `.pyi` + stdlib `lexcount.cache`), Node.js / TypeScript (`koffi` + `.d.ts` + `lexcount-native/cache`), C, C++17 (header-only RAII), Swift (SwiftPM), Ruby (stdlib `Fiddle`), Go (cgo `v2` module), WebAssembly (`wasm` + `wasm-slim`), and CLI—including full streaming (`push_bytes`, `reset`, `cost_with_input`) and pool (`len`, `preload`, `evict`, `clear`) parity.
- **Catalog & Multimodal Expansion**: Expanded the catalog to **455 model IDs** and **185 SHA-256-pinned artifacts**, including **155 image**, **98 audio** (pure-Rust WAV/FLAC/OGG-Opus/MP3 probing with opt-in resampling), **73 PDF** (with scanned-PDF warnings), and **247 priced** (42 long-context tiered) profiles.
- **CLI Ergonomics & Offline Air-Gapped Cache**: Added `lexcount cache` (`status`, `install`, `install-provider`, `verify`, `prune`, `bundle`, `import`), OS default cache discovery (`--cache` / `LEXCOUNT_CACHE`), `-q`/`--raw`, `info`, `fits`, `truncate`, `chunk`, `--file`, `count-dir`, `batch-jsonl`, and auto-detected `profile` formats.
- **Documentation, i18n & Interactive Playground**: Added 6-language README translations (English, Chinese, Japanese, Spanish, French, Korean), dark/light SVG architecture and benchmark charts, `llms.txt`, `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, `.github/` issue/PR templates and Dependabot, and a zero-framework GitHub Pages showcase & live WASM playground in `site/`.

### Changed

- **Core-Adaptive Multi-GB/s Exact Throughput**: Added oversubscribed core-adaptive intra-document parallelism across all 16 backend families and zero-copy raw-space indexing in Metaspace BPE and SentencePiece (up to **6.9 GB/s** on 16 MB inputs; **2.5×–42×** single-core and **30×–286×** multi-core faster than Hugging Face `tokenizers` `encode_fast`).
- **O(N log N) Long-Piece BPE Merging**: Upgraded `CoreBPE` merging on pieces >128 bytes from quadratic to a priority-queue + doubly-linked list to prevent stalls on repetitive or base64 inputs.
- **Zero-Dependency Runtime Audio Parsing**: Replaced `hound` in the runtime dependency tree with a pure-Rust single-pass WAV parser (`WAVE_FORMAT_EXTENSIBLE`, odd chunk padding, streamed sizes).
- **Crate Hygiene, SemVer & MSRV**: Enforced `#![warn(missing_docs)]` (zero warnings under `RUSTDOCFLAGS="-D warnings"`), marked extensible public enums/structs `#[non_exhaustive]`, standardized count/byte fields on `u64`, removed `clap` derive coupling from library enums, declared verified MSRV `rust-version = "1.91"`, set `[profile.wasm-release] strip = "none"` for clean `wasm-bindgen` feature detection, removed duplicate `unicode-properties`, and updated yanked `serde` (`1.0.229` → `1.0.230`) in `Cargo.lock`.

### Fixed

- Fixed UTF-8 char-boundary slicing in non-ASCII model-ID resolution and `decode_data_uri`, regex replacement expansion bombs, `u32::MAX` vocab-ID sentinels, overlapping `single_word` added-token matching, pricing tier inheritance, sparse-burst sampled context checks, streaming second-flush rollback seams, `.gitignore` globbing, CLI `cost --batch` / `profile` / `batch-jsonl` edge cases, and cross-binding handle lifecycle/thread safety (`Mutex`/`RWLock` heap allocation/GC finalizers/alignment & NULL checks/`allow_nan=False`/safe `u64` JS bounds).
- Hardened MP3 (`Xing`/`VBRI` CRC-16, ID3v2.4 footers, JPEG APP2 rejection), FLAC, OGG/Opus, PDF, and video parsers with randomized invariant and binary-parser fuzz tests.
- Fixed packaging & CI workflows (Python 3.9+ `package_wasm.py`, `MACOSX_DEPLOYMENT_TARGET` & dev-dep-free `THIRD_PARTY.txt`, portable manylinux Node `.so`, dynamic `wasm-bindgen-cli` version matching, scoped CI permissions) and documentation/catalog drift across quickstarts, `llms.txt`, `NOTICE`, `site/`, and live catalog capability counts.

### Security

- Hardened offline cache provisioning and runtime artifact loading with `O_NOFOLLOW`/`fstat` symlink rejection, bounded reads, HTTPS-only redirect validation, atomic writes, `HF_TOKEN` control-char validation, and strict SHA-256 + byte-length verification before parsing.

---

[Measurement results](docs/verification.md) · [Earlier releases and coverage history](docs/coverage.md) · [Feature guide](docs/application.md)
