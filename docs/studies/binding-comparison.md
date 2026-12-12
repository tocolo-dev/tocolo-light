# Generated bindings experiment

**Keep the versioned C ABI and the existing Python and Swift clients.** Use generated declarations for the parts that must match the header exactly. Language-specific code handles input validation, resource ownership and bulk calls. Reconsider UniFFI for a new client dominated by structured return values if it reduces maintenance across a representative slice of the API.

## What was compared

On December 11, 2026 we built an isolated UniFFI 0.33.0 adapter for exact `gpt-4o` text. The generated clients and the direct clients called **one Rust shared library**. Its exports include both the C ABI and a generated interface over the same `Counter` implementation. The test compares client overhead for a fixed tokenizer. It does not compare tokenizer accuracy or cold-start time.

The direct Python measurements include `text_tokens` and ctypes declarations generated from the C header. The direct Swift client uses `textTokens`. Both call the C ABI with UTF-8 input. The generated scalar API accepts either a string or borrowed bytes. Both alternatives start with a client string, so the borrowed path includes conversion to Python bytes or Swift Data. For the Python record, the direct client attaches cached metadata to a numeric result. The generated client transfers a full Rust record. Both answers include tokens, method, quality and unit.

## Warm latency

Median microseconds per call. Batch entries time the entire 32-row operation. Compare columns within a row.

| Client and input | Direct | UniFFI string | UniFFI borrowed bytes |
|---|---:|---:|---:|
| Python, 11 bytes | 0.875 | 4.264 | 2.459 |
| Python, 4,352 bytes | 35.49 | 39.77 | 36.95 |
| Python, 69,632 bytes | 553.76 | 559.32 | 555.79 |
| Python, 11 bytes with metadata | 0.894 | 6.608 | — |
| Python, 32 rows | 7.84 | 76.61 | — |
| Swift, 11 bytes | 0.031 | 0.071 | 0.037 |
| Swift, 4,352 bytes | 32.68 | 32.70 | 32.91 |
| Swift, 69,632 bytes | 520.27 | 516.43 | 521.11 |
| Swift, 32 rows | 3.14 | 9.12 | — |

For short scalar calls the generated string path took about 4.9 times as long in Python and 2.3 times as long in Swift. With borrowed bytes, the Swift gap was about six nanoseconds. In the longest case all three paths were within 1.1% of the direct median for each language. Once tokenization dominates, this test gives little reason to prefer a binding based on latency alone.

The [generated Python client](https://mozilla.github.io/uniffi-rs/latest/internals/rust_calls.html) also uses ctypes. Its string method clones a handle, allocates a Rust buffer for encoded input, invokes Rust and checks the result. The generated batch serializes individual strings and decodes individual numbers. The direct batch packs UTF-8 with offsets and fills an array of integers. Borrowed bytes avoid a string buffer transfer on scalar calls.

## Correctness and lifetime

Both clients agreed on empty strings and batches, embedded NUL, decomposed accents, CJK text, emoji, special-token literals and the longer inputs. Both rejected an unknown model. The test also compares 128 concurrent batch calls on shared counters per process. These finite checks cannot establish race freedom.

**The generated Python probe retained a Rust object after a conversion error.** A test-only live-object counter returned to zero after normal use and after malformed bytes were rejected inside Rust. Passing an unpaired surrogate to either the scalar string method or a batch raised `UnicodeEncodeError`. Each case left one additional probe alive after the Python object went out of scope and garbage collection ran. The generated code cloned the receiver before encoding the text. An encoding failure skipped the call that would consume the clone. This observation applies to the tested generator, wrapper shape and Python runtime. Require zero retained objects on these paths before considering migration. One option is to validate inputs before calling generated code and remeasure including validation.

## Scope and adoption

[Mozilla's support matrix](https://mozilla.github.io/uniffi-rs/latest/) lists full support for Kotlin, Swift and Python. Ruby receives maintenance and third-party generators vary in coverage. The experiment did not exercise Kotlin, asynchronous APIs, callbacks, files, streaming or media. Java, .NET, Node, Go, C, C++ and WebAssembly would still need their own integration and test strategy. The [Python generator](https://mozilla.github.io/uniffi-rs/latest/python/configuration.html) leaves package assembly to the project.

The adapter uses the [MPL-2.0 licensed UniFFI crate](https://crates.io/crates/uniffi/0.33.0) only in a separate experiment. Before distributing an adapter, review the runtime, generated sources and [Mozilla's distribution guidance](https://www.mozilla.org/en-US/MPL/2.0/FAQ/). Lexcount's shipping manifests and binaries do not depend on this generator.

## An optional Python extension

A separate [PyO3](https://pyo3.rs/latest/building-and-distribution) 0.30.1 experiment compared Python clients calling the same Rust image within each run. The prototype borrows Python strings, holds a strong reference to the counter during each call and detaches from the interpreter during counting. For a batch it keeps each string alive separately, even if another thread mutates the original list. The current ctypes client encodes UTF-8 and constructs buffers and offsets in Python.

| Input | ctypes, µs | PyO3, µs |
|---|---:|---:|
| 11 bytes, numeric | 0.802 | 0.054 |
| Fresh multilingual string | 1.084 | 0.313 |
| 11 bytes with metadata | 0.856 | 0.215 |
| 32 mixed rows | 7.65 | 3.50 |
| 4,352 bytes | 33.86 | 32.78 |
| 69,632 bytes | 528.65 | 520.03 |

Compare within this table. These numbers came from a different build and run than the UniFFI measurements. With four Python workers making 80 long calls in total, retaining the interpreter lock took 40.69 ms, [detaching](https://pyo3.rs/latest/parallelism) took 10.49 ms and ctypes took 10.65 ms.

One ABI3 extension loaded on macOS ARM64 CPython 3.10 through 3.14. The [parity checks](../../scripts/experiments/pyo3/check.py) compared scalar, metadata and batch results for 1,025 strings on each of two models. Other checks exercised invalid text, iterators and racing closes. The prototype allows an active operation to finish after close returns. Today's Python client waits for active calls. Keep the extension experimental until close behavior, explicit library paths, pooled and custom counters, errors and wheel installation work across the supported platforms. It adds the most value for many small independent calls.

## Reproduction

Run `bash scripts/experiments/pyo3/run.sh` with CPython on macOS or Linux for the extension comparison. Its own lock and raw measurements go to `target/pyo3/`. Both experiments use a release build with a single Rayon worker and three processes per language.

From a source checkout with Rust, CPython and Swift installed, run `bash scripts/experiments/uniffi/run.sh`. The first build needs package downloads. The script seeds a separate Cargo project from the root lock, pins UniFFI and writes its own resolved lock, clients, environment and raw trials under `target/uniffi/`. Preserve that directory's `probe/Cargo.lock` to repeat the exact transitive dependency selection.

- Apple M5 Max, macOS 27.2.1 ARM64, Rust 1.100.1 release with thin LTO and `ffi,parallel`, Swift 6.4.2 with `-O`, CPython 3.13.1. One Rayon worker isolates the call path.
- Three fresh processes per language. Each workload rotates the first client, discards two warm-up rounds and records twelve rounds per process. Cells show medians of 36 per-round means on this machine. The host also ran sequential package checks.
- Short text is `hello world`. Longer inputs repeat a multilingual code line 64 or 1,024 times. Batches repeat eight short edge cases four times. Swift uses a JSON string for full metadata, so only Python has a comparable structured-record row.
