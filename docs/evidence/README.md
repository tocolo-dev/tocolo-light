# Empirical Evidence Archive

This directory stores machine-readable measurement snapshots (`*.json`) used by Lexcount's regression tests (`tests/counts.rs`, `tests/user_message.rs`, `tests/audio.rs`) and documented in [docs/studies/](../studies/) and [docs/verification.md](../verification.md).

These files are intentionally **excluded** from published `crates.io`, PyPI, npm, and WebAssembly packages via `Cargo.toml` `include` and packaging scripts.
