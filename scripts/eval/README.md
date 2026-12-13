# Evaluation & Replay Scripts

This directory contains historical and standalone benchmark/verification scripts used to validate Tocolo against upstream provider SDKs, Hugging Face checkpoints, and archived API receipts (see [docs/verification.md](../../docs/verification.md)).

To check or refresh the text history estimates in `data/chat_frames.json`, follow the [pinned template replay](../../docs/studies/user-messages.md#text-history-estimates).

For day-to-day catalog generation, packaging, and local testing, use the production scripts in the parent [scripts/](../) directory (`build_catalog.py`, `package_native.py`, `package_wasm.py`, `fetch_tokenizer.py`, `calibrate.py`).
