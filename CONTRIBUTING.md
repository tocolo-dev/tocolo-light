# Contributing to Tocolo

Thank you for contributing to **Tocolo**! Please read [AGENTS.md](AGENTS.md) and [llms.txt](llms.txt) before opening a pull request so your changes stay aligned with the project's core invariants.

## Core Principles

1. **Zero network on the counting path**: Never introduce network I/O into `Counter` or `CounterPool`. Downloads belong strictly in `src/cache_cli.rs` and the opt-in cache helper modules.
2. **Epistemic honesty**: Always report accurate `Quality` (`exact`, `formula`, or `estimate`) and `method`. Never allow `exact_text: true` to silently degrade to a proxy or snapshot fallback.
3. **Strict integrity**: Never bypass SHA-256 or byte-length verification for cached tokenizer artifacts.
4. **Pure-Rust & WASM compatibility**: Default builds must not require CMake or a C++ compiler, and `wasm32-unknown-unknown` builds must compile cleanly with zero warnings.
5. **Keep complexity lean**: Favor simple, well-tested algorithms over complex micro-optimizations that bloat maintenance burden.

## Prerequisites

- **Rust**: `1.91+` (`rust-version = "1.91"`) with `clippy`, `rustfmt`, and `wasm32-unknown-unknown`
- **Python**: `3.11+` (for packaging scripts and Python native binding tests)
- For managed checks use [a JDK and Kotlin](bindings/jvm/README.md) and the [.NET 10 SDK](bindings/dotnet/README.md). Exercise both Java bridges and test against the matching native library.
- **Node.js**: `22+` (for Node/TS and WASM tests), plus optional `clang++` (C++17), `swift` (SwiftPM), `ruby` (with the `fiddle` gem), and `go` (cgo) for native binding checks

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

# Build both WebAssembly variants and run native smoke checks on macOS or Linux
cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm
cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm-slim
cargo build --release --locked --features ffi,parallel --lib
case "$(uname -s)" in
    Darwin) ext=dylib ;;
    Linux) ext=so ;;
esac
export TOCOLO_LIBRARY="$PWD/target/release/libtocolo.$ext"
PYTHONPATH=bindings/python python3 tests/native_python.py
ruby tests/native_ruby.rb
```

For the local contract, parity and package tests, see the [verification guide](verification/README.md). The verification driver uses Python 3.13+ and uv.

For catalog updates, follow the [regeneration steps](AGENTS.md#5-adding-a-new-model-or-capability) for data files, model and cohort documentation, charts and the website.

For a new media rule, record the model ID, input units, rounding and limits alongside the source. Distinguish context usage from billable units. Add a worked example and boundary cases to `tests/media.rs` or `tests/audio.rs`. Check `Model::capabilities()` and test the corresponding request and pricing paths when applicable. Run focused checks with `cargo test --locked --test requests --test pricing --test media --test audio`.

## Pull Request Checklist

- [ ] `cargo fmt --check` passes cleanly.
- [ ] `cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings` passes with zero warnings.
- [ ] `cargo check --locked --no-default-features --lib`, `cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm`, and `cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm-slim` all pass.
- [ ] Unit and integration tests cover new behavior and bug fixes (`cargo test --locked --features cli,ffi,parallel`).
- [ ] If adding or changing an FFI operation, update `src/ffi.rs`, `bindings/include/tocolo.h` (and its Go/Swift copies), language bindings, `src/wasm.rs`, and cross-language smoke tests.
- [ ] If changing user-facing documentation or catalog stats in `README.md`, keep `docs/i18n/README.*.md` and `llms.txt` consistent and ensure all relative markdown links resolve. Run `cargo test --locked --test catalog readme_quickstarts_and_i18n_parity` to compare shell examples and check the Rust quickstart.

## License

By contributing to Tocolo, you agree that your contributions will be licensed under the [MIT License](LICENSE). Please keep discussions constructive, concise, and evidence-driven.
