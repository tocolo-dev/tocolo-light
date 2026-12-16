# Working on Tocolo Light

This repository develops the independent estimator. Work here. The pinned
Tocolo reference belongs under the ignored `target/reference` directory and
can be exported by `lab/reference.py`. Keep sibling checkouts untouched.

## Runtime contracts

- Keep the Rust core safe, `no_std`, allocation-free on the counting path,
  deterministic and offline. Never require model artifacts to build or count.
- All results are raw-text estimates. Preserve the quality, method, mode,
  family and sampling metadata. Reject unknown model IDs.
- Family IDs and mode values are part of the v1 C ABI. Append new IDs.
  Check all adapters and regenerate the self-contained cgo and SwiftPM headers
  with `python3 scripts/headers.py` when the C header changes.
- Validate arbitrary bytes. The trusted ABI requires an immutable, valid UTF-8
  buffer for the entire call. Keep unsafe code inside `bindings/native`.
- Separate fitting, development, validation and final evaluation. Never use
  external, long, English, TokenX or protected evaluation rows to fit a table. Once
  results guide changes, treat the set as validation for future work.
- Keep source archives, corpora, tokenizer caches and builds under `target/`.
  Only commit generated parameters, redistributable test cases and aggregate
  reports. See [the lab](lab/README.md) before regenerating them.

## Checks

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test --workspace --locked --offline --release
cargo check --locked --offline --target wasm32-unknown-unknown --lib
python3 scripts/headers.py --check
```

For estimator changes, compare independent counts, review the worst errors and
time both small and long inputs. The 80-case accuracy regression contains
reference counts. The separate 66-case binding contract freezes Light's
outputs and is only refreshed after reviewing a deliberate behavior change.
Exercise affected installed packages as described in [bindings](docs/bindings.md).
Keep releases separate from local validation. Record the tested host and
any untested target before making a distribution claim.
