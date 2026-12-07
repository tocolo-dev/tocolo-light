# AGENTS.md — Guide for AI Coding Agents & Contributors

This file provides a compact map of **Lexcount** so AI agents and human contributors can navigate, extend, verify, and keep the repository clean without breaking core invariants.

## 1. Core Invariants (Never Violate)

1. **Zero network calls on the counting path**: `Counter` and `CounterPool` never open sockets, require API keys, or download tokenizers at count time. Network downloads live strictly in the CLI (`src/cache_cli.rs`, gated by `--features cli`).
2. **Epistemic honesty (`Quality`)**: Every count reports `Quality::Exact`, `Quality::Formula`, or `Quality::Estimate` plus a descriptive `method` string. `Options { exact_text: true, .. }` MUST fail rather than silently falling back to a proxy or dated-snapshot alias.
3. **Strict artifact integrity**: Corrupt or length/SHA-256-mismatched cached artifacts MUST return `Error::Artifact` and never silently degrade to a proxy.
4. **Pure-Rust & WASM portability**: Default features (`fs`, `media`, `portable-spm`) must compile without CMake or a C++ compiler. `wasm32-unknown-unknown --no-default-features --features wasm` must always compile with zero warnings (gate filesystem code with `#[cfg(feature = "fs")]`).
5. **Cross-language API symmetry**: Prefer explicit `*_bytes` / `*_file` pairs (`image_bytes`/`image_file`, `wav_bytes`/`wav_file`, `audio_bytes`/`audio_file`, `pdf_bytes`/`pdf_file`) across Rust, Python, Node/TS, and WASM. Keep `bindings/include/lexcount.h`, `src/ffi.rs`, `bindings/python/lexcount/__init__.py` + `__init__.pyi`, `bindings/node/index.js` + `index.d.ts`, and `src/wasm.rs` in sync.

## 2. Repository Map

| Path | Responsibility |
| :--- | :--- |
| `src/lib.rs` | `Counter`, `Options`, `Quality`, `Count`, `Error`, `CustomFormat`, engine dispatch, `text_batch` (optional `rayon` `parallel`) |
| `src/catalog.rs` | Embedded `data/models.json` & `data/artifacts.json`, smart alias & dated-snapshot resolution |
| `src/pool.rs` | `CounterPool` (`#[cfg(feature = "fs")]`), per-artifact slot locking, `Send + Sync` static assertions |
| `src/request/` | Unified structured request engine: `mod.rs` (`Request`, `RequestCount`, `CountBreakdown`), `openai.rs` (Chat + Responses), `anthropic.rs` (Messages), `gemini.rs` (`generateContent`), `templates.rs` (single-user + open-weight multi-turn), `trim.rs` (`trim_request` with tool-pair atomicity) |
| `src/budget.rs` | `ModelLimits`, `ContextCheck`, `fits()`, incremental `truncate()`, `chunks()`, `chunk_with()`, `BatchPlanner` |
| `src/pricing.rs` | Exact-precision `PriceSheet`, `Rates`, `Usage`, `CostEstimate` (batch discounts + long-context tiers) |
| `src/stream.rs` | `StreamCounter` — O(N) incremental SSE output token & cost counter |
| `src/media.rs` | Image formulas (`Vision`), native PDFs (`PdfRule` + `scanned_warning`), `Counter::video()` |
| `src/audio.rs` | Audio formulas (`AudioMethod`), opt-in `audio_resampled()`, pure-Rust WAV/FLAC/OGG-Opus/MP3 header probing |
| `src/backends/` | Tokenizer backends: `bpe.rs` (compact zero-alloc pure-Rust BPE + Zstd OpenAI tables + verified ASCII scanners), `claude/`, `claude_legacy/`, `spm.rs` (pure-Rust SentencePiece + protobuf normalizer reader), `ranked.rs` (Tekken/tiktoken/Kimi/DashScope), `inkling.rs`, `grok.rs`, `gemini4.rs`, `nova.rs` |
| `src/ffi.rs` & `bindings/include/lexcount.h` | Uniform `lexcount_v2_*` C ABI (`#[cfg(feature = "ffi")]`) |
| `src/wasm.rs` | `wasm-bindgen` exports (`#[cfg(all(feature = "wasm", target_arch = "wasm32"))]`) |
| `src/main.rs` & `src/cache_cli.rs` | CLI entrypoint + offline cache `status`, `install`, `install-provider`, `verify`, `prune`, `bundle`, `import` (`#[cfg(feature = "cli")]`) |
| `data/` | `models.json`, `artifacts.json`, `pricing.json`, `text_mappings.json`, `featured_models.json`, `kimi_k2_controls.json` |
| `bindings/python/` & `bindings/node/` | Native Python (`ctypes` + `.pyi` + stdlib `lexcount.cache`) and Node/TS (`koffi` + `.d.ts` + stdlib `lexcount-native/cache`) wrappers |
| `scripts/` | Production tooling (`build_catalog.py`, `package_native.py`, `package_wasm.py`, `calibrate.py`, `fetch_tokenizer.py`, `model_inventory.py`, `validate_live.py`) + historical eval scripts in `scripts/eval/` |
| `docs/` | Core guides (`application.md`, `architecture.md`, `coverage.md`, `models.md`, `verification.md`), model studies in `docs/studies/`, raw JSON measurements in `docs/evidence/`, archive in `docs/archive/` |

## 3. Standard Verification Commands

Run these before committing any change:

```sh
# 1. Format & lint across all targets and features
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings

# 2. Check minimal & WebAssembly feature matrices
cargo check --locked --no-default-features --lib
cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm

# 3. Fast debug tests (~4s) + exhaustive release unit tests (~0.7s, runs 39,850-input Claude sweep)
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib

# 4. Full asset-cache parity suite (when LEXCOUNT_TEST_CACHE is available)
LEXCOUNT_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored

# 5. Native Python & Node binding smoke checks
cargo build --release --locked --features ffi,parallel --lib
PYTHONPATH=bindings/python LEXCOUNT_LIBRARY=$PWD/target/release/liblexcount.dylib python3 tests/native_python.py
```

## 4. Periodic Codebase Hygiene (`fossil-mcp`)

This repository uses [Fossil MCP](https://github.com/yfedoseev/fossil-mcp) periodically to catch dead code, duplicated logic (clones), and leftover AI scaffolding:

```sh
fossil-mcp --format json scan src
fossil-mcp --format json scan bindings
fossil-mcp --format json scaffolding src --include-todos
```

Note on expected benign findings:
- `src/pool.rs` `send_sync`: intentional compile-time `Send + Sync` assertion inside `const _: fn()`.
- `src/backends/claude_legacy/ctok_v3.bin.zst`: embedded Claude v3 vocabulary data, not a temporary file.
- `bindings/python` & `bindings/node` public methods: exported API surface called by external consumers.

## 5. Adding a New Model or Capability

- **New catalog model**: Update `data/artifacts.json` (pinned commit, exact `bytes`, `sha256`, `license`) and `data/featured_models.json` or `data/text_mappings.json`, then regenerate `data/models.json` and `data/pricing.json` via `python3 scripts/build_catalog.py <models-dev-api.json>`.
- **New FFI operation**: Add the request/method in `src/ffi.rs` (and `bindings/include/lexcount.h` if adding a C symbol), mirror it in `bindings/python/lexcount/__init__.py` + `__init__.pyi`, `bindings/node/index.js` + `index.d.ts`, `src/wasm.rs`, and add assertions in `tests/planning.rs`, `tests/native_python.py`, and `tests/native_node.mjs`.
