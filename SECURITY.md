# Security Policy

## Security Posture

Lexcount is designed to operate safely in offline, air-gapped, and multi-tenant server environments:

- **Zero runtime network access**: `Counter` and `CounterPool` make no network connections, open no sockets, and never read API credentials. Network access is strictly isolated to explicit cache-provisioning commands (`lexcount cache install`, `lexcount cache install-provider`, `lexcount.cache`, `lexcount-native/cache`).
- **SHA-256 & byte-length artifact pinning**: Every cached tokenizer file in `data/artifacts.json` is verified against its pinned byte length and SHA-256 digest before parsing. Corrupted or tampered files return `Error::Artifact` and are never silently accepted or downgraded.
- **Bounded parsing & memory safety**: Core tokenizer engines, media header parsers (image/WAV/FLAC/OGG-Opus/MP3/PDF), and request adapters are written in pure Rust. The C ABI (`lexcount_v2_*`) validates null pointers, UTF-8 boundaries, and slice lengths before crossing into Rust and returns structured JSON errors rather than panicking across FFI boundaries.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, a panic/UB across the C ABI, a hash-verification bypass, a denial-of-service parsing bug on untrusted text/media inputs, or a cache path-traversal issue):

1. **Do not** open a public issue with exploit details.
2. Report it privately via GitHub Security Advisories for this repository (or contact the maintainers directly with a minimal reproduction, affected version, and impact summary).
3. We aim to acknowledge reports within 72 hours and publish a fix and advisory promptly once verified.
