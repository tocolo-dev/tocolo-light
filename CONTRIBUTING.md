# Contributing to Tocolo Light

Thank you for your interest in contributing! Tocolo Light stays valuable by staying **tiny, fast, safe, offline, and dependency-free**.

## Core Invariants (Non-Negotiable)

1. **`#![no_std]` and `#![forbid(unsafe_code)]`** in the core `tocolo-light` crate, clean under `RUSTFLAGS="-W missing-docs"` and **zero third-party Rust dependencies**.
2. **Zero heap allocations** on all token-counting, streaming, fragment, truncation, chat, tool, and media paths.
3. **C ABI v1 stability**: Keep `tocolo_light_v1_abi_version() == 1`, preserve all existing symbols, enum values, struct layouts, and 100% parity with the frozen 66-case `tests/contract.tsv`. New exports must be additive. Use `python3 scripts/fixtures.py` to check both v1 and v3 outputs before changing either contract.
4. **Footprint budgets**:
   - Compressed `.crate` must stay well under `5 MiB` (currently `3.6 MiB`).
   - Full `v1 + v3` WASM must stay below the project budget of `8 MiB` (currently `7.10 MiB`).
   - Edge `universal-only` WASM (`tocolo-light/universal`) must stay under `1 MiB` raw and compressed (currently `317.0 KiB` raw / `195.2 KiB` gz9).
5. **Header sync**: `bindings/include/tocolo_light.h` is canonical. After editing it, run `python3 scripts/headers.py` to sync Go and Swift copies.

## Local Verification Checklist

Before submitting a pull request (or releasing directly from a laptop), run the all-in-one local CI script from a clean working tree:

```sh
python3 scripts/verify_local.py --quick   # Rust lints, docs, tests, and WASM checks (~20s)
python3 scripts/verify_local.py           # Local checks, reporting any TypeScript or .NET skips
python3 scripts/verify_local.py --require-all  # Include both for a release rehearsal
```

Individual commands executed by `scripts/verify_local.py`:

```sh
cargo fmt --all --check
python3 scripts/headers.py --check
python3 scripts/check_links.py

cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo clippy --no-default-features --all-targets --locked --offline -- -D warnings
cargo clippy --lib --tests --no-default-features --features universal-only --locked --offline -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked --offline -p tocolo-light
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features --features universal-only --locked --offline -p tocolo-light
RUSTFLAGS="-D missing-docs" cargo check --lib --locked --offline -p tocolo-light

cargo test --workspace --locked --offline
cargo test --no-default-features --locked --offline
cargo test --lib --tests --no-default-features --features universal-only --locked --offline
cargo test --examples --locked --offline

cargo package --locked --offline -p tocolo-light
python3 scripts/test_crate.py
```

When touching the C ABI, WASM, playground, or any language binding, also run:

```sh
python3 scripts/package.py --abi3
python3 scripts/test_packages.py
python3 scripts/test_bindings.py --go-race c go ruby swift jvm browser
```

See [docs/releasing.md](docs/releasing.md) for optional tool environment variables (`TYPESCRIPT_TGZ`, `JNA_JAR`, `KOTLIN_HOME`, `PLAYWRIGHT_CORE`, `CHROMIUM`).

## Scope Guidelines

- **In scope**: Core estimator performance/footprint improvements, catalog freshness (`scripts/sync_check.py`), bug fixes, C ABI & binding parity, CLI usability, documentation, and tests.
- **Out of scope**: Network downloads, tokenizer files, runtime dependencies, volatile API pricing tables, or framework-specific RAG/agent orchestration (those belong in higher-level libraries built on top of Tocolo Light).
