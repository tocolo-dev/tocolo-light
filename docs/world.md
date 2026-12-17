# A better multilingual fit at the same runtime cost

**Corrected reached 1.88% weighted error on 109,428 unseen Wikipedia
paragraphs across 235 languages.** It took 168 ns per call at the median
and was at least 39× faster than regular Tocolo for every tokenizer
tested. Direct took 88 ns at 2.52% error. For a cheaper estimate,
sampling 768 interior bytes in three-byte groups took 59 ns at 3.40%.

These are experimental Rust scorers. These numbers describe a particular
workload, with training and test paragraphs from the same source. The
[current Rust API](v2.md) still uses the older tables. It does considerably
worse on uncommon scripts.

## Compare the choices

Read a row left to right. A lower error, time or energy is better. A higher
speedup or percentage within 5% is better. Error uses the entire test set.
Timing uses a fixed subset of 5,640 of those paragraphs, 24 per language.

| Method | Error | Within 5% | Time per text | CPU J per million | Speedup vs Tocolo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Known bytes ÷ 4 | 34.07% | 6.7% | ~0.7 ns | 0.004 | ~17,000× |
| Unicode scalars ÷ 4 | 50.85% | 2.6% | 17 ns | 0.144 | 663× |
| V2 Fast | 18.12% | 22.5% | 93 ns | 0.721 | 124× |
| V2 Balanced | 16.06% | 25.7% | 169 ns | 1.315 | 68× |
| Three-byte stride, 768 B | 3.40% | 68.4% | 59 ns | 0.447 | 195× |
| Three-byte stride, 3 KiB | 3.14% | 69.1% | 66 ns | 0.512 | 176× |
| **Direct** | **2.52%** | **75.6%** | **88 ns** | **0.688** | **130×** |
| **Corrected** | **1.88%** | **85.7%** | **168 ns** | **1.274** | **69×** |
| Corrected, both alignments up to 256 B | 1.86% | 86.7% | 186 ns | 1.405 | 62× |
| Tocolo sampled | 0% on timed subset | 100% on timed subset | 11,618 ns | 70.345 | 0.99× |
| Tocolo regular | 0% | 100% | 11,518 ns | 70.369 | 1× |

The 19 exact local tokenizer families each use the same set of texts.
For each family, divide the sum of absolute token differences by the
number of reference tokens. Average those percentages equally across
families. “Within 5%” averages family hit rates for individual texts
with at least 20 tokens. Speedup is the median of within-family ratios.
Dividing the two median times can give a slightly different result.

The M5 Max timings use three processes with five trials per process at
about 100 ms per trial. Each holds one resolved family at a time. CPU
joules are [macOS task energy estimates](energy.md). One µJ per text
equals 1 J per million texts. Corrected used about 1/55 of the CPU energy
of regular Tocolo at the median, with the smallest saving around 1/32.
These results exclude setup, text conversion and model switching. See
the [adapter measurements](distribution-lab.md) for those tradeoffs.

## What changed

The [first multilingual test](languages.md) exposed major blind spots.
We brought in [WiLI-2018](https://zenodo.org/records/841984), a collection
of Wikipedia paragraphs. Each training example supplied up to 240 UTF-8
bytes, ending on a character boundary. After excluding duplicates and
overlap, 112,122 additional examples went into the same offline training
process. No Wikipedia text, tokenizer or language classifier is needed
at runtime. All inputs use the same fast path for a given tokenizer.

- **Three-byte stride** makes one lookup per three adjacent bytes.
  New budgets test how few 24-byte windows we need. The number in the
  name is the maximum sampled interior size. Real document ends and
  repeated-input checks are additional.
- **Direct** makes one lookup per two bytes, retaining one byte of left
  context. **Corrected** adds a second, hashed correction that also sees
  the next byte. We trained both even and odd alignments, still running
  only one at a time unless explicitly testing overlap.
- For all three the only change to the ordinary counting path was
  the weights. The optional thinning experiment below changes the loop.
  [Storage per tokenizer](distribution-lab.md#switching-families) remains
  16 or 17 MiB for the large direct tables before repeated-run handling.

| Validation or test set | Earlier dual Corrected | Wider Direct | Wider Corrected | Both alignments through 4 KiB |
| --- | ---: | ---: | ---: | ---: |
| Earlier validation, 100,270 | 2.83% | 3.52% | 2.82% | 2.73% |
| Mixed validation, 13,712 | 2.73% | 3.24% | 2.57% | 2.48% |
| FLORES validation, 167,641 | 9.62% | 3.94% | 3.11% | 2.93% |
| WiLI test, 109,428 | 9.72% | 2.52% | 1.88% | 1.77% |

The largest gains came on scripts previously missing from calibration.
On FLORES, Burmese fell from 56.74% to 1.86% and Armenian from 36.64% to
2.08%. The number of language and script columns under 5% increased
from 48 to 190 of 204. Mistral Large was still at 5.19% for Corrected.
A second alignment through 4 KiB got all 19 family averages under 5%
on this validation set. Kikuyu remained a weak point at 9.88% for
Corrected. The multilingual gains cost accuracy on some other inputs.
On mixed validation, math went from 2.58% to 2.96% and Rust from
2.28% to 2.45%. Short questions still had 6.12% error.

## When mistakes matter

On WiLI, the highest family error for Corrected was 2.98%. GPT-5.5's
o200k had 2.47%, Gemma 4 had 2.68%, Qwen 4 had 2.21% and Llama 4 had
2.50%. Individual predictions can be far worse. Among texts with at
least 20 tokens, the average of family 90th percentile misses was 5.82%.
The corresponding 99th percentile was 10.98%. About 0.70% undercounted
by more than 10%. In one Telugu paragraph the Mistral estimate was 98
tokens against 40. For one Bishnupriya Manipuri paragraph Gemma 4 got
48 against 82. Use exact counting near a hard limit.

A paired sensitivity check resampled all 235 language labels with
replacement 4,000 times, taking each selected language's full set of
paragraphs and all 19 families together. The middle 95% of Corrected
errors spanned 1.68% to 2.10%. Direct's excess error over Corrected
spanned 0.54 to 0.74 percentage points. These intervals describe changing
the mixture of these languages. Different sources and text types could
change the results much more.

## Can we beat dividing by four without touching the contents?

There is a measurable lower bound on the error of **any** method that
sees only length. Group texts by identical lengths for each tokenizer.
Even with hindsight, no single answer per group beats the median in
total absolute error. Subtracting the sum of the smaller half from that
of the larger half gives the minimum possible absolute error. A length
seen only once incurs zero error under this optimistic comparison.

| Inputs | Bytes ÷ 4 | Best possible with byte length | Best possible with character length | Best possible with both |
| --- | ---: | ---: | ---: | ---: |
| Earlier validation | 32.35% | 19.61% | 22.82% | 12.16% |
| Mixed validation | 29.05% | 17.19% | 23.56% | 9.14% |
| FLORES | 36.77% | 23.02% | 33.88% | 13.38% |
| WiLI | 34.07% | 19.71% | 29.16% | 5.05% |

These are dataset-specific [lower bounds](length-bound.json). They do
not predict the performance of any deployable function. On the mixed
set, 13,127 of 13,712 inputs share a byte length with at least one
other input. Content information is necessary to reach the 5% target.

## How much content is enough?

The thinned variants reuse the wide stride table, spreading the sampled
triples across groups of four, six or eight bytes. They vary placement
to avoid always observing the same phase of a repeated pattern. They
keep the standard stride path below 96 bytes and for potential ASCII
runs. With longer texts they read up to 256 triples and rescale by the
number of bytes covered. Times below are medians over four representative
families on the mixed validation set. Errors average all 19 families.

| Loop | Time | CPU J per million | Mixed error | FLORES error | WiLI error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three of eight | 23.8 ns | 0.175 | 5.35% | 7.40% | 5.01% |
| Three of six | 27.1 ns | 0.197 | 4.90% | 6.64% | 4.40% |
| Three of four | 33.1 ns | 0.239 | 4.31% | 5.82% | 3.83% |
| Three-byte stride, 384 B | 35.5 ns | 0.255 | 4.93% | 5.38% | 4.01% |
| Three-byte stride, 768 B | 42.7 ns | 0.314 | 4.03% | 5.18% | 3.40% |
| Direct, 1 KiB | 57.5 ns | 0.428 | 3.61% | 4.02% | 2.72% |
| Direct | 65.8 ns | 0.499 | 3.24% | 3.94% | 2.52% |
| Corrected | 109.0 ns | 0.821 | 2.57% | 3.11% | 1.88% |

The four timing profiles were o200k, Gemma 4, Llama 4 and Qwen 4.
On 40 mixed contexts around 128k o200k tokens, the 1 KiB Direct cap
took 0.20 µs and 1.45 µJ at 4.44% median family error. The 768 B stride
was faster at 0.12 µs but missed by 5.33%. Corrected used up to 16 KiB
of interior bytes and took 6.40 µs and 42.77 µJ at 1.77%. Tocolo sampled
used 438 µs and 11,013 µJ at 0.78%. Regular Tocolo used 695 µs and
23,801 µJ. The last two averaged roughly 11.5 and 10.2 active cores.

## Data separation and verification

WiLI training and test use their designated partitions. We kept full
test paragraphs after removing 1,430 blanks or duplicates and 6,642
overlaps. None entered training. The frozen weights were checked on
the three earlier validation sets before scoring the test split. All
2,079,132 reference counts agreed with independent encoders using the
same frozen tokenizers. No provider endpoint was queried. The WiLI test
becomes validation for later designs informed by its results.

See the [full aggregates](world.json) and [reproduction steps](../lab/README.md#multilingual-paragraphs-and-sampling).
