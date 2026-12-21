# Counting complete long documents

**Candidate Fast averaged 3.86% weighted error and Balanced 2.52%** on
832 unmodified contexts across 19 tokenizer families. Both were below
5% on every family overall. Individual counts can still miss by a
third. Qwen 4 had the highest average error with both modes, 4.87%
and 3.29% respectively.

## What the estimates mean for a request

| Method | Weighted error | Within 5% of actual | Average signed error |
| --- | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 17.26% | 14.8% | +3.98% |
| Unicode scalars ÷ 4 | 32.99% | 9.5% | −19.30% |
| V2 Fast | 4.72% | 65.5% | +1.96% |
| V2 Balanced | 3.50% | 76.4% | +1.13% |
| Candidate Fast | 3.86% | 69.9% | +2.17% |
| Candidate Balanced | 2.52% | 85.5% | +0.99% |

Weighted error sums absolute token misses and divides by actual tokens
within each family, then averages the 19 percentages. The signed column
allows misses in opposite directions to cancel. The middle column gives
each of the 15,808 estimates equal weight. All had at least 20 reference
tokens. Division rounds up.

The 95% bootstrap intervals for weighted error were 3.65–4.09% for
Fast and 2.38–2.67% for Balanced. The paired improvement was 1.15–1.52
percentage points. The 2,000 resamples keep each source's size fixed,
drawing documents with replacement and applying the same draws to all
methods and families. These intervals describe variation in this set.

## Where misses concentrate

| LongBench group | Texts | Bytes ÷ 4 | Characters ÷ 4 | Fast | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| DuReader | 55 | 14.67% | 65.10% | 5.85% | 3.87% |
| GovReport | 43 | 25.34% | 25.22% | 3.25% | 1.57% |
| LCC | 82 | 18.04% | 18.04% | 3.45% | 2.13% |
| Multi-News | 104 | 14.57% | 13.95% | 4.30% | 2.87% |
| MultiFieldQA English | 88 | 16.01% | 16.36% | 3.47% | 2.25% |
| MultiFieldQA Chinese | 92 | 18.52% | 65.68% | 5.98% | 4.06% |
| NarrativeQA | 20 | 13.72% | 13.63% | 3.91% | 2.91% |
| Qasper | 107 | 19.28% | 19.11% | 3.23% | 2.71% |
| QMSum | 26 | 7.71% | 7.68% | 3.58% | 3.24% |
| RepoBench-P | 88 | 12.87% | 12.79% | 4.56% | 2.72% |
| VCSUM | 127 | 22.50% | 60.91% | 2.85% | 1.48% |

The 95th percentile of absolute percentage error was 10.84% for Fast
and 7.60% for Balanced. Their worst misses were 38.89% and 33.52%.
Both came on the same Chinese MultiFieldQA context with Qwen 4.
Balanced overestimated by more than 10% on 2.23% of all counts and
underestimated by more than 10% on 0.032%. The corresponding Fast
rates were 6.24% and 0.13%. Chinese MultiFieldQA and DuReader account
for 298 of the 357 Balanced misses above 10%. These are useful
targets for further validation. The [character and pair experiment](han.md)
tests them on a separate reading suite. An exact tokenizer remains necessary
for hard limits.

## Does adaptive sampling help?

The [new sampler](../lab/progressive.rs) starts with 16 windows of
32 bytes. Each stage covers the whole document with evenly distributed
windows. Doubling the number of windows keeps the original scores
and fills in the gaps. A deterministic permutation breaks up regular
patterns. The endpoints use the true neighbors. After 16, 32 and 64
windows, we compare the estimated standard error of the window mean
with 2%, 3% or 4% of that mean. We stop at 128 windows regardless.

The test measures variation between window scores. A systematically
biased estimate can look stable. The thresholds provide no confidence
guarantee. The worker verifies that disabling early stopping reproduces
the ordinary fixed 4 KiB result for every input. Only the Fast pair
scorer is used in this comparison.

| Policy | Average byte budget or cap | Weighted error | Within 5% | Families averaging ≤5% |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 512 cap | 5.98% | 52.1% | 1 |
| Fixed | 1,024 cap | 4.60% | 60.2% | 13 |
| Fixed, current Fast | 2,048 cap | 3.86% | 69.9% | 19 |
| Fixed | 4,096 cap | 3.28% | 77.2% | 19 |
| Fixed | 8,192 cap | 3.00% | 81.5% | 19 |
| Stop at 4% | 2,056 mean | 4.13% | 67.6% | 18 |
| Stop at 3% | 3,152 mean | 3.53% | 74.4% | 19 |
| Stop at 2% | 3,998 mean | 3.30% | 77.1% | 19 |

The 4% policy spent about as much of the input budget as Fast. Its
point estimate was worse. The paired interval for that difference
spans −0.01 to +0.55 percentage points. The strictest policy had
to go to 4 KiB for 14,971 of 15,580 eligible counts. The 3% policy
stopped early for 6,482 of them. The budgets omit lookaround,
endpoint handling and run checks. For short inputs we use the
ordinary 4 KiB policy. The six-byte correction in Balanced is a
separate improvement that no stopping rule here could recover. The
[full-scan comparison](multirate.md) tests allocating fewer lookups
to corrections, as well as reading every byte.

## Time and CPU energy

On these long inputs **Fast took less time and energy than scanning
UTF-8 to count Unicode characters** at the median. A Rust string
already stores its byte length, so the byte rule remains much faster.
Languages with cached character counts have a different tradeoff.

| Rust method | Weighted error | µs per call | CPU µJ per call | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 17.26% | ~0.00068 | ~0.0041 | ~559,337× |
| Unicode scalars ÷ 4 | 32.99% | 0.949 | 7.41 | 407× |
| V2 Fast | 4.72% | 0.604 | 4.26 | 609× |
| V2 Balanced | 3.50% | 2.206 | 17.64 | 166× |
| Fast, 512 B | 5.98% | 0.235 | 1.60 | 1,608× |
| Fast, 1 KiB | 4.60% | 0.456 | 3.09 | 810× |
| **Candidate Fast, 2 KiB** | **3.86%** | **0.865** | **5.90** | **427×** |
| Fast, 4 KiB | 3.28% | 1.511 | 10.71 | 245× |
| Fast, 8 KiB | 3.00% | 2.583 | 18.72 | 149× |
| Stop at 4% | 4.13% | 0.917 | 5.91 | 391× |
| Stop at 3% | 3.53% | 1.464 | 9.30 | 263× |
| Stop at 2% | 3.30% | 1.844 | 11.60 | 201× |
| **Candidate Balanced** | **2.52%** | **3.639** | **25.16** | **102×** |
| Regular Tocolo | 0% | 392.32 | 2,577 | 1× |
| Sampled Tocolo | 0.054% | 389.50 | 2,511 | 1.01× |

The [meter](energy.md) used three processes and five trials each
per family on an Apple M5 Max. We took the median latency, CPU
energy and paired ratios separately. Energy includes all threads
in the measured process. Regular and sampled Tocolo used about 1.49
and 1.46 CPU cores respectively. Light used one. Model resolution and
UTF-8 conversion are outside these Rust calls. Measurement overhead
is significant for the byte length control.

Relative to sampled Tocolo the median speedups were 428× for Fast
and 101× for Balanced. The CPU energy ratios were 429× and 101×.
For much smaller texts, both speed and energy ratios
[fall considerably](confirm.md#cpu-cost-on-the-same-inputs).

## When regular and sampled Tocolo diverge

Of 832 documents, only **ten** were large enough for the default
sampler to consider skipping any text. The pinned Tocolo version
requires more than 32 windows of 1,024 bytes to fit within a quarter
of the input. That makes 131,076 effective bytes the first eligible
length. No document in this set falls exactly on the boundary.

All **15,618** counts on the other 822 documents matched regular
Tocolo. The 190 counts on the ten largest documents all changed.
On just those inputs, sampled Tocolo had **0.77%** weighted error
and missed by at most **1.99%** on any one count. This illustrates
why mixing input sizes can hide how the sampler behaves. See the
[long-context comparison](confirm.md#does-that-speedup-hold-on-another-mix)
for a larger fraction of eligible requests.

## Design and data

The [reader](../lab/document_inputs.py) takes the context field from
[LongBench](https://huggingface.co/datasets/zai-org/LongBench)
as supplied. There is no concatenation, prompt wrapper, cropping or
added question. We drew 128 rows per task and shuffled task priority.
The filter dropped 238 blank or duplicate texts and 338 overlapping
passages. It checks normalized 96-character fragments at 24-character
steps in previously accepted material against every offset in the
candidate. This reduces repetition but cannot prove semantic independence.

The remaining documents contain 26,560,173 UTF-8 bytes. They range
from 1,246 to 210,429 bytes, with a median of 25,383. Of these, 820
exceed 4 KiB, 307 exceed 32 KiB, and only ten exceed 131,076 bytes.
The [candidate](confirm.md) was already fitted. Commit `e41b67e`
fixed the comparison before scoring. Regular Tocolo agreed with
local tiktoken or Hugging Face Tokenizers on all 15,808 counts,
122,473,875 tokens across the 19 families. The [runner](../lab/document_benchmark.py)
also verified Fast and Balanced against the previous worker on
four earlier panels.

[Aggregate results](documents.json) · [Reproduction](../lab/README.md#intact-documents-and-progressive-samples)
