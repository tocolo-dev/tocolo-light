# Evaluation & Replay Scripts

This directory contains historical and standalone benchmark/verification scripts used to validate Lexcount against upstream provider SDKs, Hugging Face checkpoints, and archived API receipts (see [docs/verification.md](../../docs/verification.md)).

For day-to-day catalog generation, packaging, and local testing, use the production scripts in the parent [scripts/](../) directory (`build_catalog.py`, `package_native.py`, `package_wasm.py`, `fetch_tokenizer.py`, `calibrate.py`).
