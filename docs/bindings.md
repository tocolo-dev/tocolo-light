# Binding compatibility

Use a counter for each model and reuse it across calls. Open it in strict mode when a raw text estimate would be unacceptable. The integer methods below omit the quality and method fields. Inspect the full result before relying on an integer for admission or billing.

| Interface | Build or runtime target | Raw integer | Edited document |
|---|---|---|---|
| Rust | Rust 1.91+, edition 2024 | `text_tokens` | `recount` |
| Python | Python 3.11+. PyO3 on supported GIL-enabled CPython builds, ctypes elsewhere | `text_tokens` | `recount` |
| Node / TypeScript | Node 22+, ES modules, Koffi 3.5.x or compatible 3.x | `textTokens` | `recount` |
| Browser / WebAssembly | ES modules, WebAssembly, BigInt, BigUint64Array, UTF-8 text encoder and decoder | `textTokens` | `recountJson` |
| C | C11 consumer, ABI v2 | `tocolo_v2_text_tokens` | `tocolo_v2_recount` |
| C++ | C++17 | `text_tokens` | `recount_json` |
| Go | Go 1.22 language level, cgo enabled, C toolchain | `TextTokens` | `RecountJSON` |
| Ruby | Ruby 3.3+, Fiddle 1.x | `text_tokens` | `recount` |
| Swift | SwiftPM tools 5.9+, Foundation | `textTokens` | `recountJson` |
| Java | 64-bit [JDK 17/21 with JNA or JDK 22+ with FFM](../bindings/jvm/README.md) | `tokens` | `recountJson` |
| Kotlin/JVM | Same JAR as Java, targeting JVM 17 or 22. Tests pin Kotlin 2.2.21 | `tokens` | `recountJson` |
| C# | `net10.0` package for .NET 10 and 11 | `TextTokens` | `Recount` |

These are package targets and source requirements. Platform availability also depends on the native library and the publishing matrix. The WebAssembly builds have no dependency on a native shared library. Use the full package for bundled OpenAI tables. See the [build and usage examples](examples.md).

## Choosing a runtime

Use the latest security patch of a maintained release. As of December 2026, those include [CPython 3.11–3.15](https://devguide.python.org/versions/), [Node 22, 24 and 26](https://nodejs.org/en/about/previous-releases), [Ruby 3.3, 3.4 and 4.0](https://www.ruby-lang.org/en/downloads/branches/), [Go 1.26 and 1.27](https://go.dev/doc/devel/release) and [.NET 10 and 11](https://dotnet.microsoft.com/en-us/platform/support/policy/dotnet-core).

Package minimums can admit retired releases such as Node 23. The `go` directive and [Swift tools version](https://docs.swift.org/package-manager/PackageDescription/PackageDescription.html) set language and build requirements. Use a maintained compiler for both. The Python wheel tag `cp310-abi3` identifies the native extension ABI. The Python code requires 3.11 or newer.

[CI](../.github/workflows/ci.yml) tests the listed Node, Ruby, Go and .NET releases. Java and Kotlin run on [JDK 17, 21, 25 and 27](https://adoptium.net/support/). The matrix samples CPython 3.11, 3.13 and 3.15. It also verifies that pip selects the ctypes package on free-threaded CPython 3.14 and 3.15. Additional runtime checks reuse Linux artifacts. Swift runs on the macOS runner.

## Structured requests

Use the provider adapter for a Chat Completions, Responses, Anthropic or Gemini payload. The canonical count, profile, trim and comparison operations accept Tocolo’s own [request format](../src/request/mod.rs). Each message has a `role` and an array of `content` parts. Define tool schemas under `parameters`. Unknown fields are rejected so a typo cannot silently drop part of a prompt. Keep application metadata outside the canonical request.

## Edited documents

Pass the **entire current text** on every call. Compare the result with an ordinary raw count of that revision. The same quality, unit and method apply. Where tokenizer boundaries permit reuse, the counter can skip work on unchanged regions. Other inputs receive a full count. Use streaming for append-only output.

Recounting can retain one previous document of up to 4 MiB per open counter. Use a distinct counter per document or tenant. Recount an empty string to discard the cached input. Close the counter when finished. Ordinary counting does not use or clear this cache. These lifetime controls do not promise secure memory erasure.

## Native integration

- Pair the binding with the native library from the same release, operating system and architecture. Matching the ABI major alone does not establish the availability of newer entry points. Use a trusted installation path. No wrapper should load a library path supplied in a model request.
- The [C header](../bindings/include/tocolo.h) specifies buffer sizes, ownership and release functions. Use byte lengths, including for strings with embedded NULs. Keep buffers alive and unchanged until the call returns. C and C++ callers must coordinate close with active operations. C++ chunks and truncation views borrow the input string.
- Python, Node and Ruby declarations are generated from that header. Run `python3 scripts/generate_abi.py --check` from a checkout with Clang available. Keep metadata and prices in their documented result types. WebAssembly exposes integer results as BigInt. Node rejects unsafe numeric conversions.
- Go wrapper copies share the same lifetime. Closing any alias closes that handle. Ruby rejects `dup` and `clone` of native handles. Java and Kotlin use `AutoCloseable`, and .NET counters implement `IDisposable`. Release WASM counters via `free()` when done.
- The generic JSON interface accepts operations that can read local files in native builds. Expose a narrow set of operations and constrain paths when processing untrusted requests.

## JSON operation contract

[The operation manifest](../verification/operations.json) describes the top-level wire format accepted by `tocolo_v2_count`. Each request has an `op` tag. Fields marked `default` may be omitted, and fields marked `nullable` also accept JSON null. A particular model can still require dimensions, prior usage or another setting. Result names ending in `[]` denote arrays. `ByteRange` is a pair of UTF-8 offsets with an exclusive end. Object fields are the minimum promised keys. Read the unit on each response, including image counts that can represent encoder positions.

[The contract tests](../scripts/verification/test_operations.py) check the manifest against independently maintained fixtures. With `PYTHONPATH=bindings/python` and `TOCOLO_LIBRARY` pointing to the built runtime they also probe the native decoder. Set `TOCOLO_TEST_CACHE` to the provisioned release cache for result and error replay. Run `python3 -m unittest discover -s scripts/verification -p test_operations.py` from a checkout.
