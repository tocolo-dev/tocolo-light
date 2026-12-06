# Changelog

## 2.0.0 · December 6, 2026

- The default Rust library uses portable SentencePiece and supports all six pinned model files without CMake. The opt-in native reference remains available for independent comparisons.
- Rust applications can load verified artifact bytes directly, use a shared counter pool, and target WebAssembly. Enable the `cli` feature to build the command-line program and `ffi` to export the C interface. Existing v1 ABI operations are available in FFI builds.
- Python and Node support in-process batch counting, catalog lookup, pooled counters and in-memory image, WAV and PDF inputs. Scalar and packed text batches return integers across the C boundary. Python wheels include typing information.
- GPT-4o Chat Completions, Amazon Ergo text conversations, measured Claude Messages and Google SDK structured requests have explicit model-specific adapters. Unsupported fields return errors.
- The library provides model limits, overflow checks, UTF-8 text shaping, batch planning and overridable offline rate sheets. The catalog includes limits for 238 IDs and flat pricing for 192 IDs.
- The CLI can inspect a tokenizer cache, verify a local import or explicitly download a pinned file. Native archives include dependency notices, and macOS packages use a relocatable library identifier.

[Measurement results](docs/verification.md) · [Earlier releases and coverage history](docs/coverage.md) · [Feature guide](docs/application.md)
