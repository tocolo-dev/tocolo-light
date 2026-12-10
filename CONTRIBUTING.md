# Contributing to Lexcount

Thank you for contributing to **Lexcount**! Please read [AGENTS.md](AGENTS.md) and [llms.txt](llms.txt) before opening a pull request so your changes stay aligned with the project's core invariants.

## Core Principles

1. **Zero network on the counting path**: Never introduce network I/O into `Counter` or `CounterPool`. Downloads belong strictly in `src/cache_cli.rs` and the opt-in cache helper modules.
2. **Epistemic honesty**: Always report accurate `Quality` (`exact`, `formula`, or `estimate`) and `method`. Never allow `exact_text: true` to silently degrade to a proxy or snapshot fallback.
3. **Strict integrity**: Never bypass SHA-256 or byte-length verification for cached tokenizer artifacts.
4. **Pure-Rust & WASM compatibility**: Default builds must not require CMake or a C++ compiler, and `wasm32-unknown-unknown` builds must compile cleanly with zero warnings.
5. **Keep complexity lean**: Favor simple, well-tested algorithms over complex micro-optimizations that bloat maintenance burden.

## Development Setup

```sh
# Rust toolchain (stable + clippy + rustfmt + wasm32 target)
rustup component add clippy rustfmt
rustup target add wasm32-unknown-unknown

# Run core checks
cargo fmt --check
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --features cli,ffi,parallel
cargo test --locked --features cli,ffi,parallel
```

## Pull Request Checklist

- [ ] `cargo fmt --check` passes cleanly.
- [ ] `cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings` passes with zero warnings.
- [ ] `cargo check --locked --no-default-features --lib`, `cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm`, and `cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm-slim` all pass.
- [ ] Unit and integration tests cover new behavior and bug fixes (`cargo test --locked --features cli,ffi,parallel`).
- [ ] If adding or changing an FFI operation, update `src/ffi.rs`, `bindings/include/lexcount.h` (and its Go/Swift copies), language bindings, `src/wasm.rs`, and cross-language smoke tests.
- [ ] If changing user-facing documentation or catalog stats in `README.md`, keep `docs/i18n/README.*.md` and `llms.txt` consistent and ensure all relative markdown links resolve.
