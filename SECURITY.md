# Security Policy

## Integrating Tocolo

`Counter` and `CounterPool` count locally without network access or credentials. The CLI and the Python and Node cache helpers can download tokenizers when explicitly requested. Cached catalog artifacts must match their pinned byte length and SHA-256 before parsing. Install from a trusted distribution and keep executable, library and cache paths under application control.

- Choose the operation and options in your application. Generic JSON operations include **local file access**. Avoid forwarding arbitrary requests, paths, cache locations or library overrides from clients. Prefer text, dimensions, durations and bounded in-memory inputs.
- Apply input, batch, concurrency and memory limits appropriate to your service. Use process isolation and time limits for untrusted files or custom tokenizers. A digest identifies a file. It does not guarantee that parsing the contents will be cheap.
- Use a separate handle per document or tenant for incremental recounts. A handle may retain the last eligible revision (up to 4 MiB). An empty recount or closing the handle releases the snapshot without secure erasure. Prefer ordinary text counting for sensitive content.
- Follow the [C header](bindings/include/tocolo.h) for ownership, buffer lengths and handle lifetimes. Error checks cannot establish pointer validity, alignment or exclusive access. Keep input buffers live for the entire call and never free a handle during a call.
- Verify release checksums before installation. For source builds, use the reviewed lockfiles. [Verification](verification/README.md) covers packaged clients and release checks.
- Prefer byte inputs for uploads. Explicit file paths follow symlinks to regular files. Cache entries and directory scans reject final symlinks. These checks do not confine paths to a directory or prevent replacement of a parent directory. Keep the cache in a trusted location.
- Use a trusted native library and verify package digests. The optional Java 17/21 binding adds a JNA native dispatcher. Keep its JAR and extraction directory private to the application.
- Keep the [optional live probes](docs/live-verification.md) outside applications and untrusted CI jobs. Use a separate, limited key for those probes. Keep keys and receipts out of version control.

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `2.1.x` | Release candidate under review |
| Earlier versions | Local development milestones |

## Scope

- **In scope**: Memory safety or UB across the `tocolo_v2_*` C ABI (`src/ffi.rs`, `bindings/`), SHA-256 or byte-length verification bypasses in artifact/cache loading, path-traversal or symlink-escape bugs in `tocolo cache` / `tocolo.cache` / `tocolo-native/cache`, and algorithmic complexity / OOM denial-of-service on untrusted text, JSON, or media inputs.
- **Out of scope**: Caller-supplied invalid/freed raw C pointers violating the preconditions documented in [bindings/include/tocolo.h](bindings/include/tocolo.h), upstream third-party tokenizer weights/licenses, and empirical token-count drift on closed hosted model aliases (which are explicitly labeled `Quality::Estimate` and tracked as normal accuracy issues).

## Reporting a Vulnerability

If you discover a security vulnerability:

1. **Do not** open a public issue or pull request with exploit details.
2. Report it privately via the repository's **Security → Advisories → Report a vulnerability** workflow on GitHub with a minimal reproduction, affected version/target, and impact summary.
3. We aim to acknowledge reports within 72 hours and publish a fix and coordinated advisory promptly once verified.
