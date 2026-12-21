# Where a 5% goal holds and where it breaks

A change to **training alone** brought Corrected from 3.19% to 2.73%
weighted error on our [mixed panel](panel.md). It still took 109 ns per
text. On a separate test across 204 language and script combinations
the same estimator missed by **9.62%**. It beat both length rules, but
only one of 19 tokenizer families stayed under 5% on this broader set.

These are private experiments. The current Rust API and language packages
are unchanged. [Full results](languages.json) include every family, the
per-language breakdown, individual hit rates, bias and timing ranges.
The [follow-up](world.md) tests a broader fit on a separate paragraph
set and reports smaller-budget experiments.

## Two changes we can measure separately

1. Add 71,100 calibration sentences in 14 additional languages from
   [Tatoeba](https://tatoeba.org/en/downloads). Fit the same three-byte
   stride, Direct and Corrected scorers. These are the `wide` rows.
2. Direct and Corrected predict token starts in pairs of bytes. A text
   used to contribute only pairs starting at even offsets. Fit twice
   with half the regression weight per alignment. At odd offsets the
   first byte is missing, so subtract the known first token from the
   target. At runtime the `dual` rows still use just one alignment.
   The table sizes, loop and sampling budget are unchanged.

We also tested adding the two predictions at runtime, restoring the
first token and rounding only once. The `overlap_short` variant limits
this to inputs of 256 bytes or less. The `hybrid` uses that same path on
short inputs and dual Direct on longer ones. It needs both fitted tables.

| Internal method | Earlier 100,270 | Mixed 13,712 | FLORES 167,641 | Mixed ns | CPU J per million |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | 32.35% | 29.05% | 36.77% | ~0.7 | 0.005 |
| Unicode scalars ÷ 4 | 35.23% | 35.07% | 50.72% | 18.9 | 0.144 |
| Three-byte stride | 3.93% | 3.80% | 14.27% | 50.6 | 0.384 |
| Wider three-byte stride | 3.91% | 3.55% | 13.57% | 50.4 | 0.382 |
| Direct | 3.37% | 3.41% | 12.30% | 65.8 | 0.498 |
| Dual Direct | 3.31% | 3.16% | 10.93% | 66.0 | 0.502 |
| Hybrid | 3.13% | 3.04% | 10.24% | 92.0 | 0.696 |
| Corrected | 2.94% | 3.19% | 11.34% | 109.9 | 0.828 |
| Wider Corrected | 2.97% | 2.84% | 10.49% | 110.0 | 0.827 |
| **Dual Corrected** | **2.83%** | **2.73%** | **9.62%** | **108.8** | **0.824** |
| Overlap through 256 bytes | 2.80% | 2.70% | 9.59% | 119.3 | 0.905 |
| Overlap through 4 KiB | 2.78% | 2.66% | 9.58% | 178.6 | 1.384 |

Weighted error means total absolute misses divided by reference tokens
for each family, averaged equally across 19 exact families. Fractions
are rounded only for display. Both earlier sets are validation here.
For example, the new short-input policy puts 80.42% of mixed calls with
at least 20 tokens within 5% and misses by 0.90 tokens on average below
20. Even a two-token miss matters on a nine-token question.

The time and energy columns use the mixed inputs only. They show medians
for o200k, Gemma 4, Llama 4 and Qwen 4 on the same M5 Max, using three
processes per family and five trials per process. The two length controls
come from the original 19-family panel. The [CPU accounting
method](energy.md) estimates task energy. A difference of one nanosecond
here is too small to rank. On the 40 long o200k contexts Dual Corrected
took 6.28 µs at 1.34% error. The short-input policies make identical
predictions on these long texts.

## Check what got worse

- On the mixed validation set, ordinary Corrected to Dual Corrected
  improved Finnish from 6.11% to 3.57% and Swahili from 6.69% to 3.08%.
  English dialogue worsened from 1.49% to 2.12% and Rust from 2.21%
  to 2.28%. The short-question subset still missed by 6.44%.
- On the separate [FLORES-200 evaluation](https://www.nature.com/articles/s41586-024-07335-x),
  Dual Corrected averaged 3.12% on the 14 newly covered language codes,
  3.86% on the earlier 15 and 10.43% elsewhere. Giving each column equal
  weight produced 9.64%. Only 48 of 204 columns were within 5% on average.
  Burmese was worst at 56.74%, followed by Armenian at 36.64% and
  Sinhala at 34.66%. The median column was 9.43%. Joining sentences
  into longer passages helped little, moving from 9.77% to 9.06%.
- Across FLORES, cl100k had 3.66% error, o200k 11.55%, Qwen 4 11.42%,
  Llama 4 13.38% and Gemma 4 19.05%. Using o200k alone hides substantial
  differences between families. The additional runtime pass did little
  to resolve this. Training coverage is the higher priority.

## Evaluation protocol

The [pinned FLORES mirror](https://huggingface.co/datasets/yash9439/flores200/blob/main/devtest.parquet)
has 1,012 rows per column. A common shuffle picks 800 single sentences
per column. The remainder form disjoint groups of eight with four in
the final group. We removed 698 blanks or duplicates and 369 overlaps
with earlier material or accepted rows. Each of 167,641 retained inputs
was counted independently using tiktoken 0.14.0 or Hugging Face
tokenizers 0.22.2 and the corresponding frozen tokenizer. All 3,185,179
raw-text counts agreed with the pinned reference. Translations of the
same sentence are correlated. The number of documents is not a count of
independent experiments.

The stress set is validation for any work informed by these findings.
[Reproduction and an interactive count command](../lab/README.md#language-coverage)
use only local assets once prepared.
