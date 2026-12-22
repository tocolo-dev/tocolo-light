# Security Policy

## Security Model

Tocolo Light is designed as a pure offline computation library:

- **Zero network access**: No sockets, HTTP clients, DNS lookups, telemetry, or runtime asset downloads exist anywhere in the library, CLI, or bindings.
- **Memory-safe Rust core**: The `tocolo-light` crate compiles with `#![forbid(unsafe_code)]`, `#![no_std]`, and zero third-party runtime dependencies. All lookup tables are static read-only arrays compiled directly into the artifact.
- **Strict input validation**:
  - Public C ABI, CLI, Python, JS/WASM, and native bindings validate UTF-8 boundaries and reject invalid UTF-8 bytes or unpaired UTF-16 surrogates.
  - `ByteStream` rolls back atomically on invalid UTF-8 or integer overflow.
  - C ABI `*_valid_utf8` entry points are reserved strictly for trusted language bindings that already guarantee valid UTF-8 (e.g., CPython `PyUnicode_AsUTF8AndSize`, Rust `&str`, Java `StandardCharsets.UTF_8`, Swift `withUTF8`).
  - Native C/C++ ABI functions check null pointers, bounds, mode codes, and overflow before writing output structs.
  - The standalone HTML playground renders all user input via safe DOM text nodes (`textContent` / `createTextNode`) with zero external network requests.

## Reporting a Vulnerability

Please **do not** open a public issue for suspected memory-safety bugs (in the C ABI wrapper `bindings/native`, Python `accelerator.c`, or language FFI layers), parser/DoS issues, or packaging supply-chain problems.

Instead, report vulnerabilities privately to the repository maintainers via GitHub Security Advisories (once the public repository is live) or direct maintainer contact, including:

1. Affected component (Rust core, CLI, C ABI, WASM, or specific language binding) and version/commit.
2. Minimal reproducer input or test harness.
3. Expected vs. observed behavior.

We aim to acknowledge reports within 72 hours and ship a verified fix with a regression test.
