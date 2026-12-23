# Security Policy

## Security Model

The library estimates token counts locally. Counting needs no credentials,
telemetry, network service or external tokenizer files. The Rust core uses
`#![forbid(unsafe_code)]` and `#![no_std]`. Its lookup tables are read-only.
It has no third-party runtime dependencies.

### Caller responsibilities

- Treat all counts as estimates. Verify the full request separately before
  enforcing a hard context limit. A fixed percentage margin can miss overflows.
- Use the checked C entry points for arbitrary bytes. The trusted
  `*_valid_utf8` entry points require valid, immutable UTF-8 throughout the
  call. Both sets of functions require live storage of the specified length,
  aligned input arrays and valid, separate output storage. The library cannot
  determine the actual capacity or lifetime of a pointer.
- Use matching native libraries and headers. Check the ABI version and
  handle errors before using results. Synchronize access to mutable stream
  state. Use a copy for an independent checkpoint.
- Bound input sizes and output volume from untrusted sources. The CLI reads
  whole files or records into memory. Bindings may allocate encoded text
  and result arrays. High overlap can make the total output much larger
  than the source. Test native stack space on constrained workers.
- Use `ByteStream` or an equivalent byte-stream adapter for UTF-8 that may
  split within a scalar. Check the final state for incomplete input.

See [binding requirements](docs/bindings.md) and the
[integration guide](docs/integrations.md).

## Reporting a Vulnerability

Please **do not** open a public issue for suspected memory-safety bugs (in the C ABI wrapper `bindings/native`, Python `accelerator.c`, or language FFI layers), parser/DoS issues, or packaging supply-chain problems.

Instead, report vulnerabilities privately to the repository maintainers via GitHub Security Advisories (once the public repository is live) or direct maintainer contact, including:

1. Affected component (Rust core, CLI, C ABI, WASM, or specific language binding) and version/commit.
2. Minimal reproducer input or test harness.
3. Expected vs. observed behavior.

We aim to acknowledge reports within 72 hours and ship a verified fix with a regression test.
