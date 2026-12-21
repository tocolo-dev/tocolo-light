# The cost of a count in the calling language

**On complex strings in CPython, Fast spent another 98 ns per call
over dividing the stored character count by four. Weighted error
fell from 31.17% to 2.92%.** Character count was within 5% on only
5.3% of requests with at least 20 tokens. Fast was within 5% on
79.6% and Balanced on 86.6%.

The baseline makes sense when a cheap rough guess is enough. Python
already knows how many characters a string holds. Learning about its
contents requires touching the string. On long inputs, what matters
most is whether the caller has usable UTF-8 bytes ready.

## Where the time goes

The two tests used 2,601 [math, API and emoji inputs](confirm.md)
and 832 [intact documents](documents.md). Here the unit of time
changes by column. One microsecond is 1,000 nanoseconds.

| Input to the Fast candidate | Complex, ns | Documents, µs |
| --- | ---: | ---: |
| Rust, borrowed text | 83 | 0.86 |
| CPython, existing string | 127 | 1.00 |
| CPython, bytes requiring validation | 135 | 7.72 |
| CPython, decode to a fresh string then count | 204 | 13.27 |
| Node, string to Wasm | 254 | 12.45 |
| Node, bytes to Wasm with validation | 251 | 21.84 |
| Node, text already in Wasm | 167 | 1.08 |

For comparison, just decoding a long document in Python and dividing
the character count by four took 6.06 µs. Reusing the existing
string took 0.039 µs for the same operation. The low conversion cost
on repeated calls is **a warm path**. A one-off call on a new
non-ASCII string may require a new UTF-8 representation.

Keep one native implementation and reuse it. In Node, consider an
optional native adapter if the main use is large strings. In a
browser, keeping data in Wasm helps a pipeline that already has it
there. A one-shot estimate from JavaScript still pays for moving
the text. The Rust sampling budget alone cannot cap that cost.

The offline [scorecard](../lab/scorecard.py) can show the cost
relative to any of the measured baselines for each caller. Use
`--all-methods` to include decoding, validation and staging controls.

```sh
python3 lab/scorecard.py --caller python --relative characters
python3 lab/scorecard.py --caller node --relative tokenx --all-methods
python3 lab/scorecard.py --caller go --relative tokenestimate --test documents
```

## Comparisons using the same inputs

Lower is better in each column. Weighted error sums absolute
differences and divides by the number of actual tokens. CPU energy
is estimated in joules per million calls. Regular Tocolo produced the
same counts as the independently checked reference on these inputs.
It is a native comparison, as is sampled Tocolo.

### Math, API fragments and emoji

| Caller and method | Error | ns/call | CPU J/million |
| --- | ---: | ---: | ---: |
| Rust, bytes ÷ 4 | 28.42% | 0.67 | 0.0042 |
| Rust, Fast | 2.92% | 83 | 0.64 |
| Rust, Balanced | 2.79% | 160 | 1.16 |
| Rust, regular Tocolo | 0% | 1,736 | 10.65 |
| Rust, sampled Tocolo | 0% | 1,775 | 10.67 |
| Python, characters ÷ 4 | 31.17% | 29 | 0.23 |
| Python, Fast | 2.92% | 127 | 0.97 |
| Python, Balanced | 2.79% | 212 | 1.55 |
| Python, ToCount linear all | 29.34% | 316 | 2.54 |
| Python, ToCount linear English | 30.60% | 317 | 2.54 |
| Python, ToCount default | 11.87% | 25,565 | 192.40 |
| Python, ZLogic | 19.74% | 41,751 | 270.74 |
| Node, code units ÷ 4 | 30.58% | 3.51 | 0.031 |
| Node, Fast | 2.92% | 254 | 1.97 |
| Node, Balanced | 2.79% | 352 | 2.54 |
| Node, TokenX | 10.88% | 7,927 | 58.78 |

### Intact documents

| Caller and method | Error | µs/call | CPU J/million |
| --- | ---: | ---: | ---: |
| Rust, bytes ÷ 4 | 13.53% | 0.00067 | 0.0042 |
| Rust, Fast | 3.39% | 0.86 | 5.93 |
| Rust, Balanced | 2.11% | 3.62 | 25.01 |
| Rust, regular Tocolo | 0% | 350.43 | 2,478 |
| Rust, sampled Tocolo | 0.05% | 343.63 | 2,437 |
| Python, characters ÷ 4 | 34.96% | 0.039 | 0.31 |
| Python, Fast | 3.39% | 1.00 | 7.41 |
| Python, Balanced | 2.11% | 3.83 | 27.31 |
| Python, ToCount linear all | 33.95% | 0.345 | 2.69 |
| Python, ToCount linear English | 34.65% | 0.343 | 2.68 |
| Python, ToCount default | 20.13% | 3,471 | 26,033 |
| Python, ZLogic | 14.57% | 3,178 | 20,776 |
| Node, code units ÷ 4 | 34.96% | 0.0037 | 0.030 |
| Node, Fast | 3.39% | 12.45 | 86.35 |
| Node, Balanced | 2.11% | 16.56 | 117.26 |
| Node, TokenX | 8.85% | 560.91 | 4,128 |

**Within Node, Balanced used 4.4% of TokenX's time on the first test
and 3.0% on the second.** Its CPU energy costs were 4.3% and 2.8%.
TokenX still gave the closer answer for 200 complex inputs and 198
documents. Native regular Tocolo took 22% and 62% of TokenX's time.
Differences between languages, runtimes and algorithms all contribute
to that comparison.

### Kimi K2.6

The target tokenizer changes here. This table compares across
languages. The [Go binding study](kimi.md) measures the caller
overhead separately on an earlier parameter set.

| Method | Complex error | ns/call | CPU J/million | Document error | µs/call | CPU J/million |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Go, TokenEstimate | 29.40% | 1,126 | 6.86 | 14.62% | 119.64 | 807.24 |
| Go, TokenEstimate sampled | 29.34% | 1,038 | 6.43 | 14.76% | 42.09 | 296.82 |
| Rust, Fast | 2.78% | 85 | 0.64 | 4.86% | 0.94 | 5.92 |
| Rust, Balanced | 3.09% | 174 | 1.17 | 3.23% | 3.83 | 25.33 |
| Rust, regular Tocolo | 0% | 1,794 | 9.93 | 0% | 453.98 | 3,018 |

## What the cost includes

The [Rust candidate](confirm.md) estimates raw text, with a model
resolved before the loop. The private bindings compile this same
estimator for one family. The Python and Node callers each have to
return identical counts to Rust for every string and byte array.
The [driver](../lab/client_benchmark.py) checks this before timing,
then checks every timed run against the frozen input and build hashes.

* **CPython** uses the compiled extension with an existing `str`.
  Repeated calls can reuse the UTF-8 representation. The checked bytes
  case validates the entire input. The decode test starts with UTF-8
  bytes, builds a new Python string and counts it on every call.
* **Node** starts with a JavaScript string. Each call checks the input,
  encodes it into Wasm memory, estimates the count and clears the
  temporary bytes. The byte input has to be copied and checked. The
  resident comparison uses validated UTF-8 already in the Wasm
  instance. It omits that staging cost and is a private control.
* **Divide by four** rounds up. The JavaScript string length measures
  UTF-16 code units. Python uses Unicode code points and Rust's stored
  byte length measures UTF-8. These differ most on non-ASCII text.

Every run uses the same two sets of raw inputs as the native
measurements, including the same order. Program startup, reading
input files, preparing the model and loading tables are excluded.
The [meter](energy.md) records elapsed time and estimated process CPU
energy across five rotations in each of three fresh processes on
an Apple M5 Max. CPU energy per call in microjoules is numerically
equal to CPU joules per million calls. This omits other system energy.

## Reference counts and library choices

Python and Node use the o200k reference. GPT-5.5 and GPT-4o share
this tokenizer in the pinned comparison. The Go comparison uses
the Kimi K2.6 reference. These tests establish performance on
particular inputs and versions. The overall utility of a library
also depends on language support, its intended model, setup and
which data the caller already has.

* [TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1)
  runs directly in Node.
* [ToCount 0.5](https://github.com/openscilab/tocount/tree/v0.5)
  uses its general default plus both o200k linear presets.
* [ZLogic token-calibrator](https://github.com/zlogic-labs/token-calibrator/tree/ef0e5485c27ec050e6b6f0111d44ddd74df1bed7)
  uses the stock GPT-4o model. This repository has a different
  spelling from “token-caliber”.
* [TokenEstimate 0.1.0](https://github.com/infinigence/tokenestimate/tree/v0.1.0)
  runs the Kimi K2 preset and the same sample limits as the
  [Go binding experiment](kimi.md). Here we compare it with
  candidate Rust. That earlier experiment includes Go callers for
  the revised parameters.

[All measurements](clients.json) · [Reproduction](../lab/README.md#candidate-bindings-and-other-libraries)
