# Binding compatibility

Use a counter for each model and reuse it across calls. Open it in strict mode when a raw text estimate would be unacceptable. The integer methods below omit the quality and method fields. Inspect the full result before relying on an integer for admission or billing.

| Interface | Build or runtime target | Raw integer | Edited document |
|---|---|---|---|
| Rust | Rust 1.91+, edition 2024 | `text_tokens` | `recount` |
| Python | Python 3.10+. The accelerator uses the CPython 3.10 stable ABI on supported GIL-enabled builds | `text_tokens` | `recount` |
| Node / TypeScript | Node 20+, ES modules, Koffi 3.5.x or compatible 3.x | `textTokens` | `recount` |
| Browser / WebAssembly | ES modules, WebAssembly, BigInt, BigUint64Array, UTF-8 text encoder and decoder | `textTokens` | `recountJson` |
| C | C11 consumer, ABI v2 | `lexcount_v2_text_tokens` | `lexcount_v2_recount` |
| C++ | C++17 | `text_tokens` | `recount_json` |
| Go | Go 1.22+, cgo enabled, C toolchain | `TextTokens` | `RecountJSON` |
| Ruby | Ruby 3.1+, Fiddle 1.x | `text_tokens` | `recount` |
| Swift | SwiftPM tools 5.9+, Foundation | `textTokens` | `recountJson` |
| Java | 64-bit JDK 22+ with native access enabled | `tokens` | `recountJson` |
| Kotlin/JVM | Same JAR and Java runtime, compiler targeting JVM 22. Tests pin Kotlin 2.2.21 | `tokens` | `recountJson` |
| C# | .NET 10, `net10.0` | `TextTokens` | `Recount` |

These are package targets and source requirements. Platform availability also depends on the native library and the publishing matrix. The WebAssembly builds have no dependency on a native shared library. Use the full package for bundled OpenAI tables. See the [build and usage examples](examples.md).

## Edited documents

Pass the **entire current text** on every call. Compare the result with an ordinary raw count of that revision. The same quality, unit and method apply. Where tokenizer boundaries permit reuse, the counter can skip work on unchanged regions. Other inputs receive a full count. Use streaming for append-only output.

Recounting can retain one previous document of up to 4 MiB per open counter. Use a distinct counter per document or tenant. Recount an empty string to discard the cached input. Close the counter when finished. Ordinary counting does not use or clear this cache. These lifetime controls do not promise secure memory erasure.

## Native integration

- Pair the binding with the native library from the same release, operating system and architecture. Matching the ABI major alone does not establish the availability of newer entry points. Use a trusted installation path. No wrapper should load a library path supplied in a model request.
- The [C header](../bindings/include/lexcount.h) specifies buffer sizes, ownership and release functions. Use byte lengths, including for strings with embedded NULs. Keep buffers alive and unchanged until the call returns. C and C++ callers must coordinate close with active operations. C++ chunks and truncation views borrow the input string.
- Python, Node and Ruby declarations are generated from that header. Run `python3 scripts/generate_abi.py --check` from a checkout with Clang available. Keep metadata and prices in their documented result types. WebAssembly exposes integer results as BigInt. Node rejects unsafe numeric conversions.
- Go wrapper copies share the same lifetime. Closing any alias closes that handle. Ruby rejects `dup` and `clone` of native handles. Java and Kotlin use `AutoCloseable`, and .NET counters implement `IDisposable`. Release WASM counters via `free()` when done.
- The generic JSON interface accepts operations that can read local files in native builds. Expose a narrow set of operations and constrain paths when processing untrusted requests.

## JSON operation contract

[The operation manifest](../verification/operations.json) describes the top-level wire format accepted by `lexcount_v2_count`. Each request has an `op` tag. Fields marked `default` may be omitted, and fields marked `nullable` also accept JSON null. A particular model can still require dimensions, prior usage or another setting. Result names ending in `[]` denote arrays. `ByteRange` is a pair of UTF-8 offsets with an exclusive end. Object fields are the minimum promised keys. Read the unit on each response, including image counts that can represent encoder positions.

[The contract tests](../scripts/verification/test_operations.py) check the manifest against independently maintained fixtures. With `PYTHONPATH=bindings/python` and `LEXCOUNT_LIBRARY` pointing to the built runtime they also probe the native decoder. Set `LEXCOUNT_TEST_CACHE` to the provisioned release cache for result and error replay. Run `python3 -m unittest discover -s scripts/verification -p test_operations.py` from a checkout.
