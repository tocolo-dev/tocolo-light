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
- [ ] Feature matrix (`--no-default-features`, `--features fs`, `wasm`, `wasm-slim`) builds cleanly
- [ ] If `data/` changed: `python3 scripts/build_site_data.py` updated `site/data.json`
- [ ] Zero network calls introduced on the counting path (`Counter` / `CounterPool`)
