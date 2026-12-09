## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Type of Change

- [ ] Bug fix
- [ ] New model / catalog or pricing update
- [ ] Tokenizer engine / performance improvement
- [ ] Binding / C ABI / WebAssembly change
- [ ] Documentation / tooling

## Verification

- [ ] `cargo fmt --check`
- [ ] `cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --features cli,ffi,parallel`
- [ ] `cargo test --locked --features cli,ffi,parallel`
- [ ] `cargo check --locked --no-default-features --lib` and WASM `wasm32-unknown-unknown` target build cleanly
- [ ] Zero network calls introduced on the counting path (`Counter` / `CounterPool`)
