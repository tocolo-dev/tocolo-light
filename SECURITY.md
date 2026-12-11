# Security Policy

## Security Posture

Lexcount is designed to operate safely in offline, air-gapped, and multi-tenant server environments:

- **Zero runtime network access**: `Counter` and `CounterPool` make no network connections, open no sockets, and never read API credentials. Network access is strictly isolated to explicit cache-provisioning commands (`lexcount cache install`, `lexcount cache install-provider`, `lexcount.cache`, `lexcount-native/cache`).
- **SHA-256 & byte-length artifact pinning**: Every cached tokenizer file in `data/artifacts.json` is verified against its pinned byte length and SHA-256 digest before parsing. Corrupted or tampered files return `Error::Artifact` and are never silently accepted or downgraded.
- **Bounded parsing & memory safety**: Core tokenizer engines, media header parsers (image/WAV/FLAC/OGG-Opus/MP3/PDF), and request adapters are written in pure Rust. The C ABI (`lexcount_v2_*`) validates null pointers, UTF-8 boundaries, and slice lengths before crossing into Rust and returns structured JSON errors rather than panicking across FFI boundaries.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `2.0.x` | Yes (active maintenance & security fixes) |
| `1.x` | No (upgrade to `2.0.x`) |

## Scope

- **In scope**: Memory safety or UB across the `lexcount_v2_*` C ABI (`src/ffi.rs`, `bindings/`), SHA-256 or byte-length verification bypasses in artifact/cache loading, path-traversal or symlink-escape bugs in `lexcount cache` / `lexcount.cache` / `lexcount-native/cache`, and algorithmic complexity / OOM denial-of-service on untrusted text, JSON, or media inputs.
- **Out of scope**: Caller-supplied invalid/freed raw C pointers violating the preconditions documented in [bindings/include/lexcount.h](bindings/include/lexcount.h), upstream third-party tokenizer weights/licenses, and empirical token-count drift on closed hosted model aliases (which are explicitly labeled `Quality::Estimate` and tracked as normal accuracy issues).

## Reporting a Vulnerability

If you discover a security vulnerability:

1. **Do not** open a public issue or pull request with exploit details.
2. Report it privately via the repository's **Security → Advisories → Report a vulnerability** workflow on GitHub with a minimal reproduction, affected version/target, and impact summary.
3. We aim to acknowledge reports within 72 hours and publish a fix and coordinated advisory promptly once verified.
