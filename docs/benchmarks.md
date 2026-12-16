# CPU time per count

See the [paired processing cost comparison](tocolo.md) for regular and
sampled Tocolo, all Light modes, TokenX and the length rule on identical
inputs. The measurements below come from separate runs and include cold
startup, fixed lengths and the portable Python wheel. Use numbers within
one experiment when computing speed ratios.

On this arm64 macOS 27.2.1 host, a warm native balanced
estimate on 16 KiB of ASCII took **566 ns**, versus
524 ns to count Unicode scalars and divide by four, and
25.52 µs for an exact local Tocolo count.
Tiny took 11.9 ns. If a length is already available, dividing it
by four remains much cheaper. The sub-nanosecond length benchmark is throughput
in a tight loop, close to the harness floor. Ratios against it are sensitive
to small changes in compiler output.

## English prompts and replies

Each pass counts the same 29,748 distinct strings from the [Dolly
evaluation](tokenx.md#english-prompts-and-responses). These are mean
nanoseconds per text, measured across the whole set. The table reports
the median of 11 passes after three warmups. Rust also takes the median
across three process runs, alternating the execution order of the two
libraries. All compared implementations reuse initialized counters.

| Operation | Rust | Node.js |
| --- | ---: | ---: |
| Known length / 4 | 0.48 | 4.45 |
| Count Unicode scalars / 4 | 25.41 | — |
| Tiny | 15.64 | 206 |
| Fast | 114 | 304 |
| Balanced | 183 | 412 |
| Full | 249 | 537 |
| Tocolo exact | 3,082 | — |
| TokenX | — | 9,027 |

On these inputs balanced took 7.2×
the Rust Unicode-counting time and 93×
the time to divide a JavaScript string's known length by four. It was
16.9× faster than exact Tocolo in Rust
and 21.9× faster than TokenX in Node.
Known length means UTF-8 bytes in Rust or UTF-16 units in Node. The fixed
length tests below separate short and long inputs. All measurements on
this machine include normal variation from the OS, memory and CPU load.

## Warm Rust calls

Median nanoseconds per call, lower is better. Both libraries use pre-resolved
`gpt-4o` counters. These are valid, resident UTF-8 strings. Construction, file
I/O, argument parsing, foreign function calls and text conversion are excluded.
`Bytes / 4` uses `str::len()`, while `chars / 4` uses `str::chars().count()`.
Both round up. They give the same answer on ASCII and can yield very different
answers on other scripts. Timings measure elapsed time, not energy or instructions.

### ASCII prose, logs, JSON and source code

| Bytes | Bytes / 4 | Chars / 4 | Tiny | Fast | Balanced | Full | Tocolo exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.59 | 3.43 | 8.73 | 29.66 | 29.69 | 29.57 | 137 |
| 256 | 0.57 | 9.38 | 8.67 | 106 | 106 | 106 | 548 |
| 1,024 | 0.57 | 31.93 | 8.77 | 151 | 379 | 386 | 2,141 |
| 4,096 | 0.62 | 132 | 10.52 | 169 | 481 | 1,520 | 6,830 |
| 16,384 | 0.58 | 524 | 11.86 | 195 | 566 | 6,118 | 25,522 |
| 65,536 | 0.62 | 2,074 | 12.55 | 197 | 567 | 24,656 | 96,189 |
| 1,048,576 | 0.58 | 34,734 | 8.71 | 164 | 486 | 393,516 | 1,529,802 |

### Mixed scripts and emoji

| Bytes | Bytes / 4 | Chars / 4 | Tiny | Fast | Balanced | Full | Tocolo exact |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.60 | 3.66 | 8.96 | 51.01 | 55.74 | 52.80 | 658 |
| 256 | 0.63 | 11.16 | 8.60 | 204 | 193 | 200 | 2,640 |
| 1,024 | 0.72 | 45.56 | 15.08 | 272 | 725 | 778 | 10,684 |
| 4,096 | 0.73 | 170 | 13.12 | 277 | 1,027 | 3,110 | 16,173 |
| 16,384 | 0.73 | 555 | 13.08 | 272 | 1,052 | 12,263 | 64,037 |
| 65,536 | 0.73 | 2,522 | 16.59 | 264 | 1,032 | 47,938 | 236,706 |
| 1,048,576 | 0.71 | 35,632 | 9.21 | 231 | 842 | 691,734 | 3,551,500 |

The [Rust harness](../examples/bench_input/mod.rs) rotates through 2–64
offsets of a repeated block, caps the working set around 2 MiB and uses
`black_box` on inputs and outputs. The working set changes with length.
After warmup, each point is the median of three runs of 11 batches each.
Each run contributes its median and 90th percentile. A calibration batch
runs for at least 3 ms. The 90th percentiles in [rust-timings.tsv](rust-timings.tsv)
are over batches, not individual calls. Rust 1.100.1 built Light and the
[isolated reference](../lab/README.md) serially in release mode. The reference
is Tocolo `aeb5862095ad` with `bundled-openai,portable-spm,fs,simd` and
`exact_text`. It ran single-threaded. This is one model and one hardware
environment, not a general speed claim about either library.

## Node.js

Using Node v22.17.0 on the same host, warm balanced counts were
**12.6–68.0× faster** than the default estimate from
[TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1) at the
tested sizes. In a fresh process, importing the module and counting
`hello world` once took **3.72 ms** for Light and
**1.71 ms** for TokenX. This includes module initialization,
excludes starting Node itself and allows the OS file cache to stay warm.

Median nanoseconds per call on fixed-length JavaScript strings. The length
column measures UTF-16 code units, so the baseline reads `text.length`.
Light's costs include checking strings, UTF-8 encoding, the WebAssembly call,
and clearing the input buffer.

| UTF-16 units | Length / 4 | Tiny | Fast | Balanced | Full | TokenX |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 3.05 | 101 | 122 | 122 | 122 | 1,547 |
| 256 | 3.04 | 143 | 283 | 312 | 307 | 6,076 |
| 1,024 | 3.03 | 368 | 537 | 1,049 | 1,205 | 24,021 |
| 4,096 | 3.13 | 1,490 | 1,674 | 2,227 | 5,457 | 95,003 |
| 16,384 | 3.35 | 5,724 | 5,941 | 6,524 | 21,491 | 382,521 |
| 65,536 | 3.53 | 22,907 | 22,814 | 23,723 | 87,321 | 1,614,323 |

The [Node harness](../lab/tokenx.mjs) rotates 32 fixed-size strings cut from
TokenX's benchmark chat, JSON, TypeScript and technical documentation. The
inputs were repeated, sliced and flattened before timing. Each result is the
median of 11 batches following a warmup of at least 5 ms. Cold results are the
medians of 11 separate Node processes. These microbenchmarks should not be
compared directly with the Rust table, which uses different corpora and units.

For a one-off request in a short-lived process, startup can outweigh savings.
For repeated estimates, resolve the model once and reuse it. For strict
limits, use the target tokenizer. See [accuracy](accuracy.md), [the head-to-head
comparison](tokenx.md), [Node measurements](node-timings.json) and
[reproduction commands](../lab/README.md).

## Python

The two packaged wheels used CPython 3.13.1 on the same Mac and
the English prompts and replies above. The accelerated wheel uses a small
[stable ABI](https://docs.python.org/3/c-api/stable.html) adapter. The portable
wheel calls the same library through `ctypes`. Each was checked against
3,859,856 Rust counts before timing. These are warm
mean nanoseconds per text for `tokens`, excluding the metadata object.

| Reference tokens | Texts | Inline / 4 | Function / 4 | Tiny | Fast | Balanced | Full | ctypes balanced | tiktoken |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All** | 29,748 | 33.46 | 45.67 | 74.92 | 194 | 217 | 273 | 970 | 9,151 |
| Under 20 | 12,175 | 25.72 | 36.40 | 65.88 | 87.63 | 88.50 | 91.46 | 805 | 1,245 |
| 100+ | 7,183 | 43.38 | 57.71 | 80.58 | 358 | 561 | 715 | 1,238 | 28,063 |

On all English inputs the accelerated tiny count used
2.2× the inline length-rule time and balanced used
6.5×. The accelerated balanced call was
4.5× faster than the portable binding on this run.

The [Python harness](../lab/python_speed.py) uses a generator with `sum`.
The two baselines use `(len(text) + 3) // 4` inline and in a function.
Python already stores the Unicode length. The other calls use a pre-bound
Light method or `len(encoding.encode_ordinary(text))` with tiktoken
0.14.0 and `o200k_base`. The latter also constructs token IDs.
We took the median of 11 full passes after three warmups. The strings already
had UTF-8 views. First use can incur linear conversion, and passing arbitrary
byte strings adds UTF-8 validation. These are different runtime and cache
conditions from the Rust and Node tables. [All Python timings](python-timings.json)
include the other portable modes.
