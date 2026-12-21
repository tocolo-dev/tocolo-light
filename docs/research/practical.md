# Where do the estimators struggle on technical text?

**Queries and short scientific titles are hard.** Balanced averaged
2.77% weighted error across 15,069 new texts and 19 tokenizer families.
That includes 7.58% on SQL queries and 6.93% on scientific titles.
Fast averaged 3.68%. The large volume of longer prose makes the
overall result look easier than the short tasks.

The [earlier transfer study](transfer.md) covered dialogue, multilingual
instructions, short sentences and API schemas. Here we used different
sources after freezing the two Rust builds, parameters and methods.
The estimates exclude system framing, tool overhead and special tokens.

| Method | Error | Worst family | Families ≤5% | Within 5% for texts ≥20 tokens |
| --- | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 19.45% | 25.18% | 0 | 14.0% |
| Characters ÷ 4 | 19.42% | 25.12% | 0 | 14.0% |
| V2 Fast | 4.14% | 5.56% | 16 | 64.4% |
| V2 Balanced | 3.65% | 4.79% | 19 | 69.1% |
| Three-byte stride | 4.63% | 6.12% | 14 | 56.9% |
| Direct | 4.30% | 5.75% | 14 | 60.3% |
| Corrected, larger sample | 3.57% | 4.99% | 19 | 69.2% |
| **Preview Fast** | **3.68%** | **5.10%** | **17** | **68.9%** |
| **Preview Balanced** | **2.77%** | **3.80%** | **19** | **78.1%** |
| Balanced with a 2 KiB cap | 2.92% | 3.91% | 19 | 77.8% |
| Both alignments through 4 KiB | 2.70% | 3.74% | 19 | 79.6% |

Errors are the sum of absolute misses divided by the sum of reference
tokens, averaged equally across families. The last column also gives
each family equal weight. Fast's two families above 5% were Mistral
Small 4 at 5.10% and Small 3.1 at 5.05%. The larger sample erased these
small misses on this set. It does more work on long texts.

## What we counted

| Raw input | Texts | Bytes ÷ 4 | Fast | Balanced |
| --- | ---: | ---: | ---: | ---: |
| Software issue descriptions | 442 | 17.10% | 3.89% | 3.02% |
| Software patches | 279 | 12.95% | 3.54% | 2.99% |
| Changes to tests | 302 | 16.99% | 3.86% | 2.65% |
| Questions about tables | 1,033 | 21.84% | 3.50% | 2.55% |
| SQL queries | 504 | 20.85% | 8.96% | 7.58% |
| Scientific titles | 5,176 | 26.03% | 8.01% | 6.93% |
| Scientific abstracts | 5,169 | 20.24% | 3.68% | 2.64% |
| Structured output schemas | 663 | 9.60% | 2.27% | 1.98% |
| Structured output instructions | 852 | 22.13% | 2.30% | 1.86% |
| JSON outputs | 649 | 21.46% | 2.83% | 2.42% |

The four sources were [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified),
[Spider validation](https://huggingface.co/datasets/xlangai/spider),
[SciFact](https://huggingface.co/datasets/BeIR/scifact) and the JSON
mode subset of [Hermes](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1).
Each field is its own raw string. We omitted the repeated system
instruction and screened out 1,263 empty or duplicate strings and 1,628
overlapping passages. The distribution of retained fields differs from
production traffic. All 286,311 counts matched an independent run of
tiktoken or Hugging Face tokenizers with the corresponding local assets.

The pooled error on individual inputs has a long tail. Below 20
reference tokens, 76.2% of Balanced estimates were within one token.
Among the 213,649 comparisons with at least 20, the 99th percentile
absolute relative miss was 17.9%. Balanced underestimated by over 10%
on 2.8% of these pairs. A hard budget still needs the exact count.

## Is the difference meaningful?

We resampled 7,577 source rows within their respective datasets 2,000
times, keeping related fields and all 19 tokenizer counts together.
These paired percentile intervals reflect the row mix only. They do
not measure how much a new language, source or model could shift the
result.

| Difference in weighted error | Percentage points | 95% bootstrap interval |
| --- | ---: | ---: |
| Balanced minus Fast | −0.904 | −0.956 to −0.856 |
| Balanced minus V2 Balanced | −0.882 | −0.950 to −0.818 |
| Fast minus V2 Fast | −0.465 | −0.585 to −0.366 |
| Suffix minus Direct | −0.129 | −0.175 to −0.086 |
| Fold minus Corrected | +0.029 | +0.007 to +0.053 |
| Fold with a 2 KiB cap minus Fast | +0.032 | −0.027 to +0.090 |

Balanced's 95% interval was 2.73–2.82% and Fast's was 3.62–3.73%.
The [packed lookup](fold.md) called Fold improved validation on the
earlier multilingual mix but lost a little accuracy here. That reversal
is a reason to keep testing on unrelated sources.

## Where the 10× speed goal holds

We timed o200k, Gemma 4, Llama 4 and Qwen 4 with the same technical
input and a ready Rust estimator. Time and CPU energy are medians.
Speedups are medians of the four ratios against regular Tocolo. This
is a smaller timing panel than the 19-family accuracy comparison above.

| Method | Error on four families | ns per text | CPU µJ per text | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Direct | 3.93% | 109 | 0.89 | 34.5× |
| Preview Fast | 3.45% | 190 | 1.48 | 19.7× |
| Corrected, larger sample | 3.35% | 197 | 1.52 | 18.8× |
| Fold | 3.42% | 215 | 2.02 | 17.4× |
| Balanced with a 2 KiB cap | 2.77% | 396 | 3.08 | 9.5× |
| Preview Balanced | 2.60% | 409 | 3.19 | 9.2× |
| Tocolo sampled | 0% | 3,770 | 23.51 | 1.0× |
| Tocolo regular | 0% | 3,744 | 23.37 | 1.0× |

Fast cleared the speed goal for each of the four families. Balanced
fell short on all four. These longer fields expose the cost of the
additional hash and lookup for every pair. The 2 KiB cap alone recovers
little time here. The same two modes reached 33× and 14× on the
[broader transfer workload](transfer.md). The speedup depends on the
mix of texts, even on the same [machine](energy.md).

These examples became validation data for a [follow-up on SQL and
short titles](queries.md). No examples entered training.

[Aggregate data](practical.json) · [Test protocol](../lab/README.md#technical-holdout) ·
[Source checks](../lab/practical_inputs.py) · [Bootstrap](../lab/practical_report.py)
