# How well does this transfer to other tokenizers?

**Direct and Corrected cleared both targets in all 19 families.** Each
was more than 10× faster than regular Tocolo with less than 5% weighted
error on this particular mix. The smallest speedups were 53.8× for
Direct and 28.2× for Corrected. The highest family errors were 4.55%
and 4.41%. Both are internal experiments. The [current Rust
API](v2.md) is unchanged.

We measured 13,712 new texts, totaling 6,215,919 UTF-8 bytes. A single
family stayed active for each run. See the [switching
experiment](stride.md#switching-among-19-families) before extrapolating
to a router that switches models every call.

## Reading the results

Each row describes one way to count the same texts. **Lower error,
time and energy are better.** The last column shows how often the
individual estimates were close, where higher is better.

| Method | Weighted error | Time per text | CPU J per million texts | Within 5% |
| --- | ---: | ---: | ---: | ---: |
| Known bytes ÷ 4 | 29.05% | ~0.7 ns | 0.005 | 14% |
| Unicode scalars ÷ 4 | 35.07% | 18.9 ns | 0.144 | 12% |
| Three-byte stride | 3.80% | 50.4 ns | 0.386 | 66% |
| V2 Tiny | 5.01% | 61.3 ns | 0.454 | 59% |
| **Direct** | **3.41%** | **65.9 ns** | **0.507** | **71%** |
| V2 Fast | 4.15% | 72.2 ns | 0.531 | 63% |
| **Corrected** | **3.19%** | **109.7 ns** | **0.832** | **74%** |
| V2 Balanced | 4.06% | 130.4 ns | 0.980 | 62% |
| Tocolo regular | 0% | 5,346 ns | 33.41 | 100% |
| Tocolo sampled | 0% | 5,351 ns | 33.59 | 100% |
| TokenX 2.2.1 in Node | 30.66% | 9,735 ns | 72.67 | 13% |

- Weighted error (WAPE) is the sum of absolute token misses divided by
  the total reference tokens. Calculate this for each family, then take
  their simple mean. Errors in opposite directions cannot cancel.
- Within 5% is the mean family hit rate among texts of at least 20
  reference tokens. On shorter inputs, one token already exceeds 5%.
  The mean absolute miss there was 1.19 tokens for Direct and 1.10 for
  Corrected. Both length rules round up.
- Time and energy are medians across families, after taking the median
  of five trials per process and three independent process medians. For
  speedups, pair each family with its own regular Tocolo timing before
  taking a median. That gives **81.1×** for Direct and **48.6×** for
  Corrected. Their corresponding CPU energy ratios were 65.5× and 39.9×.
- TokenX ran on the same already-loaded strings in Node 22.17.0. It
  produces one model-independent answer. Its error on the o200k column
  alone was 18.71%. Its time includes the JS implementation. See the
  [earlier mix](stride.md#all-three-gpt-4o-mixtures) for a very different
  distribution of inputs.
- The CPU counters come from [macOS task accounting](energy.md) on an
  Apple M5 Max. One microjoule per call equals one joule per million
  calls. These are CPU energy estimates for warm repeated work, including
  worker threads. They exclude user input, setup and whole-machine power.
  The sub-nanosecond length baseline is close to the cost of the loop itself.

## Where the simple rule breaks

The heuristic looks better on English conversations than on answers full
of equations. A worked answer can contain many single digits, operators
and boundaries that a byte count cannot distinguish from prose.

| Text type | Texts | Bytes ÷ 4 | Direct | Corrected |
| --- | ---: | ---: | ---: | ---: |
| English dialogue and summaries | 990 | 9.15% | 1.98% | 1.49% |
| Math questions | 1,318 | 8.23% | 2.96% | 2.49% |
| Worked math answers | 1,318 | 33.92% | 2.77% | 2.81% |
| Rust source | 589 | 30.18% | 2.34% | 2.21% |
| Multilingual passages | 4,423 | 30.96% | 4.00% | 3.76% |
| Multilingual questions | 5,074 | 32.83% | 8.27% | 7.79% |

Among inputs of at least 20 tokens, Corrected underestimated by more
than 10% in 4.84% of cases on average. Its mean family 99th-percentile
absolute percentage miss was 17.45%. On a 16 KiB Rust input the o200k
reference counted 8,568 tokens and Corrected returned 7,940. The largest
absolute miss was 772 tokens on another 16 KiB Rust input under Mistral
legacy. For tight context limits, recheck with the actual tokenizer or
provider before truncating or admitting the request.

## Model coverage

The [pinned model mapping](../lab/profiles.py) supplies representative
IDs. GPT-5.5 and GPT-4o use the same o200k text encoding in the installed
[tiktoken model map](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py).
We counted that encoding once. The GPT-5.5 runs checked it against
tiktoken and Tocolo explicitly. The other 18 exact columns each use a
different tokenizer.

| Representative | Direct error | Corrected error | Direct speedup over regular |
| --- | ---: | ---: | ---: |
| GPT-5.5 | 4.30% | 4.12% | 76.8× |
| GPT-4 | 2.23% | 1.96% | 69.6× |
| Gemma 4 31B | 3.71% | 3.60% | 56.6× |
| Llama 4 Scout | 3.87% | 3.76% | 81.1× |
| Qwen 3.5 9B | 3.81% | 3.33% | 84.0× |
| Qwen 4 35B | 3.74% | 3.29% | 79.5× |
| DeepSeek V3 | 3.50% | 3.17% | 87.2× |
| Mistral Small 4 | 3.72% | 3.74% | 79.2× |
| Mistral Large 4 | 4.55% | 4.41% | 79.2× |
| Kimi K2.6 | 3.36% | 3.16% | 89.9× |
| GLM-5 | 2.80% | 2.43% | 81.3× |

The [complete report](panel.json) includes all 26 routes. It separates
the seven estimated references. Their differences measure agreement with
local Claude, Gemini and Grok approximations. No live endpoint was called.
All numbers here concern raw text without chat framing or media.

The 260,528 exact counts agreed with a second implementation using
tiktoken 0.14.0 or Hugging Face tokenizers 0.22.2. For the latter we
disabled special tokens, padding and truncation. The checks share pinned
vocabularies and, for rank-based models, tokenizer patterns with Tocolo.
They establish local tokenizer parity. Hosted request accounting can differ.

## What changed in the lab

Direct adds one learned integer for each two bytes and their preceding
byte. Corrected adds a second lookup using a hash of the four surrounding
bytes. Training starts with actual token boundaries where available and
refines the totals across entire sequences. The runtime only reads tables
and adds integers. See [the original derivation](boundaries.md).

Six new layouts test whether less table space or a different alignment
helps. The pair variants score two adjacent boundaries. The stride
variants score three bytes at once. Figures below exclude the shared run
detector. Earlier validation used the same 100,270 texts for each family.

| Layout | Tables per family | Earlier error | Fresh error | Time | CPU J per million |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pairs, two byte-pair lookups | 64 KiB | 4.18% | 4.24% | 74.6 ns | 0.554 |
| Pooled, plus one shared 1 MiB correction | 64 KiB | 3.25% | 3.64% | 110.4 ns | 0.857 |
| Compact, plus a private hash correction | 320 KiB | 3.21% | 3.61% | 107.2 ns | 0.857 |
| Bridge, triple plus preceding pair | 16 MiB + 64 KiB | 3.77% | 3.67% | 68.1 ns | 0.506 |
| Quad, triple plus four-byte hash | 16 MiB + 256 KiB | 3.53% | 3.59% | 73.1 ns | 0.555 |
| Split, two pairs plus four-byte hash | 384 KiB | 3.61% | 3.90% | 78.0 ns | 0.594 |

Pooled cleared both targets in all 19 families while Compact narrowly
missed on Mistral Large 4. A smaller table by itself did little for
single-family speed. Direct still has a useful advantage there. The
three-byte stride scored 5.01% on Mistral Large 4 and below 5% on the
remaining 18 families.

## When sampling starts to matter

The largest text in the fresh mix was 16,389 bytes. Tocolo sampled
returned the same counts as regular throughout. On a separate check
with 40 mixed contexts of roughly 128,000 o200k tokens, subsampling
did reduce work. Below are the o200k results. The report also includes
Gemma 4 and Qwen 4 on those same strings, using regular Tocolo as the
long-context reference.

| Method | Time per context | CPU energy per context | Average active cores | Weighted error |
| --- | ---: | ---: | ---: | ---: |
| Three-byte stride | 0.44 µs | 3.34 µJ | 1.0 | 2.53% |
| Direct | 3.09 µs | 22.24 µJ | 1.0 | 1.34% |
| Corrected | 6.19 µs | 44.02 µJ | 1.0 | 1.34% |
| Tocolo sampled | 429 µs | 10,601 µJ | 11.6 | 0.74% |
| Tocolo regular | 675 µs | 23,101 µJ | 10.2 | 0% |

[Reproduce the experiment and inspect the data sources.](../lab/README.md#cross-family-panel)
