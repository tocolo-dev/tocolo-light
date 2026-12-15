# AGENTS.md — Guide for AI Coding Agents & Contributors

This file provides a compact, authoritative map of **Tocolo** so AI agents and human contributors can navigate, extend, verify, and keep the repository clean without breaking core invariants. For a machine-readable API & file index, see [llms.txt](llms.txt).

## 1. Core Invariants (Never Violate)

1. **Zero network calls on the counting path**: `Counter` and `CounterPool` never open sockets, require API keys, or download tokenizers at count time. Network downloads live strictly in the CLI (`src/cache_cli.rs`, gated by `--features cli`) and opt-in cache helper modules (`tocolo.cache`, `tocolo-native/cache`).
2. **Epistemic honesty (`Quality`)**: Every count reports `Quality::Exact`, `Quality::Formula`, or `Quality::Estimate` plus a descriptive `method` string. `Options { exact_text: true, .. }` MUST fail rather than silently falling back to a proxy or dated-snapshot alias.
3. **Strict artifact integrity**: Corrupt or length/SHA-256-mismatched cached artifacts MUST return `Error::Artifact` and never silently degrade to a proxy.
4. **Pure-Rust & WASM portability**: Default features (`fs`, `media`, `portable-spm`, `bundled-openai`, `simd`) must compile without CMake or a C++ compiler and handle all pinned `tokenizer.json` artifacts natively (`hf-tokenizers` is strictly opt-in). `wasm32-unknown-unknown --no-default-features --features wasm` and `wasm-slim` must always compile with zero warnings (gate filesystem code with `#[cfg(feature = "fs")]`).
5. **Cross-language API symmetry**: Prefer explicit `*_bytes` / `*_file` pairs (`image_bytes`/`image_file`, `wav_bytes`/`wav_file`, `audio_bytes`/`audio_file`, `pdf_bytes`/`pdf_file`) across Rust, Python, Node/TS, and WASM. Keep `bindings/include/tocolo.h` (and its self-contained copies at `bindings/go/tocolo.h` and `bindings/swift/Sources/CTocolo/tocolo.h`), `src/ffi.rs`, `bindings/python/tocolo/__init__.py` + `__init__.pyi`, `bindings/node/index.js` + `index.d.ts`, `bindings/cpp/tocolo.hpp`, `bindings/swift/`, `bindings/ruby/`, `bindings/go/`, `bindings/jvm/`, `bindings/dotnet/`, and `src/wasm.rs` in sync. New operation tags need a fixture and a bridge in each supported runtime.

## 2. Repository Map

| Path | Responsibility |
| :--- | :--- |
| `src/lib.rs` | `Counter`, `Options`, `Quality`, `Count`, `Error`, `CustomFormat`, `SpecialTokens`, engine dispatch, `text_batch`, `token_spans`, re-exports |
| `src/catalog.rs` | Embedded `data/models.json` & `data/artifacts.json`, smart alias & dated-snapshot resolution |
| `src/pool.rs` | `CounterPool` (`#[cfg(feature = "fs")]`), lock-free warm-hit `OnceLock` + per-artifact slot locking, `Send + Sync` static assertions |
| `src/request/` | Unified structured request engine, including single-item embedding inputs in `embedding.rs`, `mod.rs` (`Request`, `RequestCount`, `CountBreakdown`), `pub openai.rs` (Chat + Responses), plus `pub(crate)` `profile.rs`, `anthropic.rs` (Messages input), `anthropic/accounting.rs` (totals and prefixes), `anthropic/framing.rs` (measured adjustments), `gemini.rs`, `templates.rs`, `trim.rs` |
| `src/budget.rs` | `ModelLimits`, `ContextCheck`, `fits()`, incremental `truncate()`, `chunks()`, `chunk_with()`, `BatchPlanner` (O(N log N) FFD), `compare_text`, `compare_request` |
| `src/estimate.rs` | Shared stratified text and file sampling, empirical error intervals, conservative `check_context_sampled` and opt-in `check_context_sampled_provisional` |
| `src/pricing.rs` | Exact-precision `PriceSheet`, `Rates`, `ContextTier`, `Usage`, `CostEstimate` (`Cow<'static, str>`, `total_trillionths()`, batch discounts + long-context tiers) |
| `src/recount.rs` | Incremental document revisions on one counter. Preserve full count equality, framing, safe joins, clone isolation and bounded retention. |
| `src/stream.rs` | `StreamCounter` & `OwnedStreamCounter` — incremental output counts and costs. Eager pushes on a long run with no safe split can take quadratic total work. Use buffered feeds and query at intervals. |
| `src/media.rs`, `src/media/pdf.rs` | Image formulas (`Vision`), native PDFs (`PdfRule` + `scanned_warning`), `Counter::video()` |
| `src/audio.rs`, `src/audio/` | Audio formulas (`AudioMethod`), opt-in `audio_resampled()`, pure-Rust WAV/FLAC/Ogg/MP3 header probing and Gemini generation AIFF/Vorbis inputs |
| `src/backends/` | Pure-Rust tokenizer backends + shared `find_parallel_splits`: `bpe.rs` (OpenAI + verified ASCII scanners), `hf_bpe.rs` (native ByteLevel `tokenizer.json`), `hf_metaspace_bpe.rs` (native Metaspace BPE with raw-space indexing), `wordpiece.rs`, `unigram.rs`, `claude/`, `claude_legacy/`, `spm.rs` (pure-Rust SentencePiece + protobuf normalizer reader), `ranked.rs` (Tekken/tiktoken/Kimi/DashScope), `inkling.rs`, `grok.rs`, `gemini4.rs`, `nova.rs` |
| `src/ffi.rs` & `bindings/include/tocolo.h` | Uniform `tocolo_v2_*` C ABI (`#[cfg(feature = "ffi")]`) |
| `src/wasm.rs` | `wasm-bindgen` exports (`#[cfg(all(any(feature = "wasm", feature = "wasm-slim"), target_arch = "wasm32"))]`) |
| `src/main.rs`, `src/cache_cli.rs`, `src/dir_cli.rs` | CLI entrypoint, offline cache (`status`, `install`, `install-provider`, `verify`, `prune`, `bundle`, `import`), and `.gitignore`-aware parallel `count-dir` (`#[cfg(feature = "cli")]`) |
| `data/` | `models.json`, `artifacts.json`, `chat_frames.json`, `pricing.json`, `pricing_overrides.json`, `text_mappings.json`, `featured_models.json`, `kimi_k2_controls.json`, `openrouter_aliases.json`, `vision_processors.json` |
| `bindings/` | `include/tocolo.h` (C), `cpp/tocolo.hpp` (C++17), `python/` (PyO3 + `ctypes` + `.pyi` + `tocolo.cache`), `node/` (`koffi` + `.d.ts` + `tocolo-native/cache`), `swift/` (SwiftPM), `ruby/` (`Fiddle` gem), `go/` (cgo module `v2`), `jvm/` (Java and Kotlin), `dotnet/` (C#) |
| `scripts/` | Production tooling (`build_catalog.py`, `build_site_data.py`, `build_readme_charts.py`, `package_native.py`, `package_wasm.py`, `calibrate.py`, `fetch_tokenizer.py`, `model_inventory.py`, `validate_live.py`) + historical eval scripts in `scripts/eval/` |
| `docs/` | Core guides (`application.md`, `architecture.md`, `coverage.md`, `models.md`, `verification.md`), translations in `docs/i18n/`, model studies in `docs/studies/`, raw JSON measurements in `docs/evidence/` |

## 3. Local maintenance loop

1. Start from a known commit. Check `git status --short --branch` and use an isolated worktree for independent changes. Give concurrent agents disjoint files, build directories and verification output paths. Use an explicit project root for scratch installs, e.g. `npm install --prefix "$scratch" ...` inside a dedicated temporary directory.
2. Capture the smallest failing input, the expected result and its source. Prefer a pinned independent implementation, a manually counted fixture or a property that must hold. Distinguish local consistency from agreement with a provider. Keep public holdouts out of estimator fitting.
3. When changing the C header, run `python3 scripts/generate_abi.py` with Clang installed. Commit the generated Python, Node and Ruby declarations alongside the header. When changing Python types, update the runtime definitions in `bindings/python/tocolo/types.py`, their exports and stub. Exercise the installed wheel.
4. Add the regression beside its owning operation. Run the relevant column below, then the standard commands. Record any untested platform, optional feature or model route. Use [verification/ISSUES.md](verification/ISSUES.md) for unresolved findings with reproduction steps. For model refreshes, review [media gaps and embedding budgets](docs/multimodal.md#maintaining-coverage).

| Change | Focused check |
| --- | --- |
| Tokenization, Unicode, budgets | `cargo test --locked --features parallel --test budget` and the independent inventory for both builds |
| Request schemas, rates, media | `cargo test --locked --test requests --test pricing --test media --test audio` |
| Cache or CLI | `cargo test --locked --features cli --test cli`, plus Python and Node native tests for shared behavior |
| Bindings or packaging | Run `packages` on clean installations and `browser` for the WASM archives and playground |
| CPython accelerator | Build `python3 scripts/package_native.py --only wheel` on standard macOS or Linux CPython, install the wheel from `dist` in an isolated environment, run `python -I tests/accelerated_python.py` and run `python -I tests/native_python.py` with and without `TOCOLO_ACCELERATOR=0` |
| README examples and translations | `cargo test --locked --test catalog readme_quickstarts_and_i18n_parity` and regenerate any affected charts |
| Verification tooling | `python3 -m unittest discover -s scripts/verification` and exercise the changed lane |

The [verification guide](verification/README.md) lists prerequisites. For a release candidate, run `python3 scripts/verification/run.py release browser` on a clean commit. Run `python3 scripts/verification/report.py check` with that run's exact `evidence.json.gz` path before handing it off. A passing subset does not certify a release. When comparing performance, use the same machine, features, cache and corpus. Keep generated reports under `target/`.

After all Cargo jobs stop, `cargo clean --profile dev` in a worktree clears its debug builds. Check `cargo metadata --no-deps --format-version 1` for a shared target directory first. Keep `target/verification` for pinned assets and receipts.

### Standard verification commands

Run these before committing any change:

```sh
# 1. Format & lint across all targets and feature sets
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo clippy --locked --all-targets --features cli,ffi,parallel,hf-tokenizers -- -D warnings

# 2. Check minimal, optional native SentencePiece (needs CMake and C++), and WebAssembly builds
cargo check --locked --no-default-features --lib
cargo check --locked --no-default-features --features ffi,native-spm --lib
cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm
cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm-slim

# 3. Fast debug tests + exhaustive release unit tests (runs 39,850-input Claude sweep)
cargo test --locked --features cli,ffi,parallel
cargo test --release --locked --features cli,ffi,parallel --lib

# 4. Full asset-cache parity suite (when TOCOLO_TEST_CACHE is available)
TOCOLO_TEST_CACHE=/path/to/cache cargo test --release --locked --features cli,ffi,parallel -- --include-ignored
TOCOLO_TEST_CACHE=/path/to/cache cargo test --release --locked --features parallel,hf-tokenizers --lib native_ -- --include-ignored

# 5. Native language binding smoke checks
cargo build --release --locked --features ffi,parallel --lib
PYTHONPATH=bindings/python TOCOLO_LIBRARY=$PWD/target/release/libtocolo.dylib python3 tests/native_python.py
TOCOLO_LIBRARY=$PWD/target/release/libtocolo.dylib ruby tests/native_ruby.rb
```

## 4. Periodic Codebase Hygiene (`fossil-mcp`)

This repository uses [Fossil MCP](https://github.com/yfedoseev/fossil-mcp) to detect dead code, duplicated clones, and leftover AI scaffolding:

```sh
fossil-mcp clones src
fossil-mcp clones bindings
fossil-mcp scaffolding src
fossil-mcp scaffolding bindings
fossil-mcp dead-code src
```

Note on expected benign findings:
- `src/pool.rs` `send_sync`: intentional compile-time `Send + Sync` assertion inside `const _: fn()`.
- `src/ffi.rs` `de_u128`, `de_u128_vec`: invoked by `serde(deserialize_with = ...)`.
- `src/backends/hf_bpe.rs` / `hf_metaspace_bpe.rs` local `Sym`: function-local linked-list node structs inside `merge_large_*_spans`.
- `src/backends/claude_legacy/ctok_v3.bin.zst`: embedded Claude v3 vocabulary data, not a temporary file.

The [hosted validation script](docs/live-verification.md) runs separately from counting and CI. Planning and replay need no credentials. Refresh reads public catalogs. Only explicit execution may send synthetic probes to a provider. Never check in credentials or local receipts.

## 5. Adding a New Model or Capability

- **New raw checkpoint**. Follow the [scoped addition workflow](docs/studies/model-gaps.md#protect-existing-routes-during-refresh) and use `python3 scripts/build_catalog.py --add-pinned` to preserve existing routes and prices.
- **Broader catalog refresh**. Update `data/artifacts.json` (pinned commit, exact `bytes`, `sha256`, `license`) and `data/featured_models.json`, `data/pricing_overrides.json`, or `data/text_mappings.json`, then regenerate `data/models.json` and `data/pricing.json` via `python3 scripts/build_catalog.py <models-dev-api.json>`. Refresh charts with `python3 scripts/build_readme_charts.py`.
- **After any catalog change**, run `python3 scripts/model_inventory.py --update-readmes` and `python3 scripts/build_site_data.py`. Link to [the inventory](docs/models.md) for current totals. Run `cargo test --locked --test catalog` to check the inventory and translations.
- **New FFI operation**: Add the request/method in `src/ffi.rs` (and `bindings/include/tocolo.h` if adding a C symbol), mirror it in `bindings/python/tocolo/__init__.py` + `__init__.pyi`, `bindings/node/index.js` + `index.d.ts`, `bindings/cpp/tocolo.hpp`, `bindings/swift/`, `bindings/ruby/`, `bindings/go/`, `bindings/jvm/`, `bindings/dotnet/`, and `src/wasm.rs`, and add assertions in `tests/{budget,requests,media,pricing,catalog}.rs`, `tests/fixtures/binding_contract.json`, `tests/native_python.py`, and `tests/native_node.mjs`.
- **Documentation updates**: When updating top-level capabilities, CLI commands, or numbers in `README.md`, keep `docs/i18n/README.{zh-CN,ja,es,fr,ko}.md` and `llms.txt` in sync and run the CI local markdown link & doc-parity checks.
