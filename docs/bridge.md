# What a Python or JavaScript caller pays

On 24,642 mixed texts, **Fast took 174 ns from Python and 479 ns from
Node**, including the call into Rust. In a separate native Rust run the
same counts took 122 ns. Short calls make the cost of crossing a language
boundary visible. On long inputs the representation of the text matters
much more.

These are private o200k builds of the [Rust preview](preview.md) using
copies of the existing CPython and JavaScript adapters. No released API
or package changed. The model is resolved once. The timer includes the
host loop and call on each input, excluding imports, instantiation,
file reads and input preparation unless specifically listed. Each
language returns exactly the same estimates as Rust.

## How much does dividing by four buy?

Each part of this table uses the same [mixed test](transfer.md) and the
same o200k reference. We include the [peer measurements](transfer.md#other-libraries)
from the earlier run in their respective runtimes. They ran in separate
processes. Absolute performance depends on the host, build and workload.

| Runtime and operation | Weighted error | ns per call | CPU J per million |
| --- | ---: | ---: | ---: |
| CPython, character length ÷ 4 | 25.31% | 29 | 0.222 |
| CPython, Fast | 3.45% | 174 | 1.333 |
| CPython, Balanced | 2.46% | 341 | 2.593 |
| CPython, ToCount English | 16.28% | 321 | 2.519 |
| CPython, ToCount all languages | 18.09% | 324 | 2.532 |
| CPython, ToCount default | 30.74% | 64,178 | 454.141 |
| CPython, ZLogic token-calibrator | 16.67% | 69,210 | 420.510 |
| Node, string length ÷ 4 | 25.31% | 3.6 | 0.031 |
| Node, Fast via Wasm | 3.45% | 479 | 3.076 |
| Node, Balanced via Wasm | 2.46% | 732 | 4.956 |
| Node, TokenX | 12.76% | 12,032 | 89.439 |

Fast took about six times as long as the simple Python rule and used
about six times its CPU energy. Balanced took 11.8 times as long and
used 11.7 times its CPU energy. The ToCount English preset was slightly
cheaper than Balanced. In Node, TokenX took 16.4 times as long and about
18 times as much CPU energy as Balanced. Those ratios describe this
dataset and the earlier pinned versions. The simplest rules round up
and use existing length fields. Python counts Unicode scalars for these
inputs. JavaScript counts UTF-16 code units. Neither needs to read the
characters for that operation.

## What is inside a call?

| o200k input path | Fast on commands | Fast on mixed texts | Fast near 8k | Fast near 128k |
| --- | ---: | ---: | ---: | ---: |
| Native Rust, borrowed UTF-8 | 26 ns | 122 ns | 0.91 µs | 0.82 µs |
| CPython, reused string | 72 ns | 174 ns | 1.13 µs | 1.27 µs |
| CPython, checked bytes | 97 ns | 277 ns | 11.32 µs | 190.05 µs |
| CPython, decode then count | 193 ns | 495 ns | 29.21 µs | 589.53 µs |
| Node, string via Wasm | 152 ns | 479 ns | 27.99 µs | 393.30 µs |
| Node, UTF-8 buffer via Wasm | 156 ns | 456 ns | 15.97 µs | 242.42 µs |
| Node, valid bytes resident in Wasm | 49 ns | 213 ns | 1.30 µs | 1.22 µs |

On the mixed inputs, returning a full Python result object took 709 ns
in Fast mode. The fallback through ctypes took 912 ns for a count. Use
the compiled extension and the integer-only call in a tight loop.

The extension can reuse CPython's cached UTF-8 representation on
successive calls with the same string. The checked bytes path validates
the whole buffer. The decode row includes constructing a fresh Python
string and its first use. For perspective, on the 128k set decoding and
then just taking the character length took 242 µs.

The standard JavaScript adapter stages the entire input in Wasm each
time. The resident control deliberately leaves encoding, validation and
upload outside timing. Only trusted, immutable inputs qualify for that
path. The [separate staging experiment](staged.md) tests a way to move
selected windows instead. The Rust estimator itself never requires
WebAssembly.

## Limits and checks

The benchmarks used CPython 3.13.1, Node 22.17.0 and the
[macOS CPU energy method](energy.md). Energy is attributed to the
counting process and can include runtime background work. The same three
processes and five timed batches per method do not eliminate scheduling
noise. The Node Balanced medians on mixed texts ranged from 730 to
1,023 ns. The reused Python Balanced result on the 40 longest texts
varied from 12.2 to 30.8 µs across processes, so do not treat that
difference from native Rust as a constant binding cost.

Counts and metadata were checked on 52 boundary cases. Both adapters
rejected unknown IDs, other families, unsupported modes, malformed Unicode
and invalid UTF-8 beyond the first sample. During measurement each output
vector was checked against the Rust counts, including 24,275 short
commands and formatting cases, 660 texts near 8k and 40 near 128k.
The [report](bridge.json) includes the complete process ranges, energy,
fingerprints and per-workload accuracy. See [how to reproduce](../lab/README.md#preview-bindings)
and the [earlier packaging comparison](distribution-lab.md).
