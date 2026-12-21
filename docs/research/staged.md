# How much of a JavaScript string must cross into Wasm?

For the existing Rust UTF-8 algorithm, the JS adapter encodes the entire
string. A different estimator can sample in JavaScript first. In this
[private prototype](../lab/staged.mjs), the 4,096-unit budget transferred
**0.79%** of the bytes in 40 long contexts and reduced end-to-end call
time from 416 to 134 µs relative to V2 Balanced. It also increased weighted
error from 1.19% to 2.54%. No public adapter changed.

## One existing JavaScript string per call

The same 40 mixed contexts, about 128,000 reference tokens each. All rows
are for GPT-5.5's local o200k_base encoding. Lower is better in each
numeric column. CPU energy in µJ per call also reads as joules per
million calls. This is macOS's process estimate, including runtime work.

| What the caller does | Absolute error¹ | µs per call | CPU µJ |
| --- | ---: | ---: | ---: |
| Round UTF-16 length up after dividing by four | 8.04% | 0.0042 | 0.032 |
| Stage 512 units, check the string | 12.80% | 131 | 988 |
| Stage 1,024 units, check the string | 7.88% | 138 | 1,001 |
| Stage 2,048 units, check the string | 6.18% | 146 | 1,006 |
| Stage 4,096 units, check the string | 2.54% | 134 | 1,032 |
| Stage 2,048 units, already validated | 6.18% | 3.24 | 22.9 |
| V2 Fast with whole-string transfer | 3.24% | 386 | 2,595 |
| V2 Balanced with whole-string transfer | 1.19% | 416 | 2,710 |
| TokenX 2.2.1 | 5.61% | 15,037 | 115,055 |

¹ Sum of absolute token misses divided by all reference tokens (WAPE).
The length row uses JS string length, which can differ substantially
from a UTF-8 byte count. It skips validation.

Checking a large mixed UTF-16 string for lone surrogates dominates.
Differences among the checked sampling times are small relative to that
cost and vary between trials. Only use the prevalidated path if upstream
code has already established that the same immutable string is well
formed. The reported 3.24 µs excludes that work. Joining 16 windows
before encoding returned identical counts and took 131 µs with checking.

## Where it helps

| Inputs | Calls | V2 Fast µs / WAPE | V2 Balanced µs / WAPE | Stage 4,096 checked µs / WAPE |
| --- | ---: | ---: | ---: | ---: |
| Mixed panel | 13,712 | 0.423 / 4.73% | 0.572 / 4.57% | 0.551 / 4.60% |
| About 512 tokens | 4,966 | 1.81 / 2.02% | 2.55 / 1.51% | 2.50 / 1.51% |
| About 8k tokens | 660 | 26.2 / 3.29% | 32.7 / 1.47% | 15.2 / 2.83% |
| About 32k tokens | 168 | 94.7 / 3.53% | 108 / 1.28% | 38.1 / 2.77% |
| About 128k tokens | 40 | 386 / 3.24% | 416 / 1.19% | 134 / 2.54% |
| Escaped ASCII JSON | 40 | 21.4 / 5.86% | 36.1 / 4.91% | 4.30 / 5.33% |

The final row quotes and escapes all non-ASCII scalars in the 40 long
strings as JSON. This changes both input and truth. V8 can check these
strings very cheaply. Only 31 of the mixed calls triggered sampling.

## How it works

- Up to 8,192 UTF-16 units, encode the entire string and run V2 Full.
- Above that, take deterministic, separated 128-unit spans with smaller
  edges to avoid splitting surrogate pairs. Encode them directly into a
  reusable 24 KiB Wasm buffer, then clear the used bytes after counting.
- Apply Full to the concatenation. Multiply by the ratio of original to
  sampled UTF-16 units. This introduces artificial joins. Sampling can
  miss whole regions, and valid UTF-16 cuts can still split words or
  grapheme clusters. This count cannot stand in for a bit-identical
  Rust UTF-8 result.

Keep one Rust implementation. Offer an explicit sampled-string method
only if the host needs this tradeoff. Reusing validated UTF-8 in memory
is faster when available. See [binding overhead](distribution-lab.md).

## Checks

Node 22.17.0, Apple M5 Max, one warmed process per group per repetition,
three processes with five trials each. Input preparation, model resolution
and startup are outside the clock. Python independently reconstructed
360 UTF-16 span selections and checked scaled counts. Additional tests
cover unknown models, lone surrogates and scratch clearing. Counts for
the existing bindings matched saved Rust results on the mixed panel and
128k cases. tiktoken checked every raw reference, including escaped JSON.
These are validation workloads and one Node engine. Other browsers and
machines may behave differently.

[Measurements](staged.json) · [Reproduction](../lab/README.md#javascript-windows)
