# Counting text that is mostly Chinese

**Character pairs helped on short Chinese inputs.** They also reduced
large individual misses on the reading test. On long meeting
transcripts the ordinary Balanced estimator remained better. A
permanent switch to the character method would lose accuracy there.

## New reading test

We froze the experiment in `0b6f124` before scoring 4,577 Chinese
inputs and 2,289 Japanese controls. Regular Tocolo and an independent
tokenizer implementation agreed on all 130,454 reference counts.
We removed 331 blank or duplicate texts and 463 overlapping passages
before scoring. The route was selected on 4,472 Chinese texts in Fast
and 4,468 in Balanced. Neither route fired on a Japanese text.

| Method | Chinese error | Shorter sources | LongBench | Counts within 5% | Misses over 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 18.57% | 17.34% | 18.89% | 17.61% | 45,709 |
| Unicode characters ÷ 4 | 64.21% | 66.40% | 63.67% | 0.00% | 70,032 |
| Candidate Fast | 4.49% | 3.41% | 4.76% | 69.25% | 5,745 |
| Han Fast | 3.45% | 2.25% | 3.74% | 83.53% | 2,286 |
| Candidate Balanced | 2.99% | 2.90% | 3.02% | 75.02% | 3,919 |
| Han Balanced | 3.27% | 2.09% | 3.56% | 83.91% | 2,155 |
| Blend | 2.70% | 2.13% | 2.84% | 84.87% | 1,669 |

The first three percentages measure weighted error across Chinese
texts. The split is by source. There were 4,363 C3 and CMRC inputs
and 214 LongBench contexts. The two columns at right give each of
70,032 Chinese counts of at least 20 tokens one vote. For example,
the blend reduced underestimates above 10% from 748 to 91. The
largest remaining relative miss was 28%.

The improvement for Han Fast was 1.04 percentage points with a paired
95% interval of 0.74 to 1.32. Han Balanced worsened average error by
0.27 points with an interval of 0.02 to 0.55. The blend improved
Balanced by 0.29 points with an interval of 0.14 to 0.44.
Even the blend exceeded 5% weighted error for three families,
peaking at 5.60% on Qwen 4.

| Source | Inputs | Candidate Fast | Han Fast | Candidate Balanced | Han Balanced | Blend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C3 dialogue | 1,628 | 4.29% | 3.37% | 3.68% | 3.11% | 2.92% |
| C3 reading | 1,046 | 4.32% | 2.76% | 3.40% | 2.62% | 2.66% |
| CMRC contexts | 842 | 2.70% | 1.69% | 2.37% | 1.53% | 1.63% |
| CMRC questions | 847 | 8.23% | 5.54% | 8.07% | 5.53% | 5.63% |
| LongBench VCSUM | 68 | 2.80% | 3.64% | 1.46% | 3.68% | 1.89% |
| LongBench LSHT | 94 | 5.58% | 3.86% | 3.67% | 3.57% | 3.26% |

These examples show how a method can improve the majority of counts
and lose on total absolute misses. A few long documents contribute
many tokens. On the Japanese controls Fast averaged 3.45% and
Balanced 3.00%, identical to the ordinary results.

The isolated character fit had 16.38% Chinese error. Adding the pair
bits lowered it to 3.45% with the same 2 KiB cap. Reducing the cap
to 1 KiB or 512 bytes raised the error to 4.29% and 5.36%.

## Time and CPU energy

Han Fast improved accuracy over Fast but took 2.4 times as long.
For about 35 ns more, ordinary Balanced had lower average error.
The blend had the lowest average error in this study at the cost
of two scans on selected inputs.

| Chinese inputs | Error | ns/call | CPU J/million | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Candidate Fast | 4.49% | 188 | 1.42 | 325× |
| Pair 512 | 5.36% | 240 | 1.52 | 255× |
| Pair 1024 | 4.29% | 355 | 2.25 | 173× |
| Han Fast | 3.45% | 456 | 2.89 | 134× |
| Candidate Balanced | 2.99% | 490 | 3.54 | 124× |
| Han Balanced | 3.27% | 557 | 3.53 | 110× |
| Blend | 2.70% | 1,042 | 7.02 | 59× |
| Regular Tocolo | 0% | 60,517 | 431.49 | 1× |
| Sampled Tocolo | 0% | 60,759 | 432.56 | 1.00× |

Time and CPU energy are medians over the 19 tokenizer families,
with speed ratios calculated within each family first. The blend
exceeded 10× on 18 of 19 families. It reached 8.23× on legacy Mistral.

On programming, SQL and translation inputs the added selector and
occasional alternate scan changed Fast from 59 to 67 ns and Balanced
from 115 to 118 ns. These times use four families. Across those same
four families, Han Fast lowered weighted error from 3.00% to 2.97%.
This modest change makes the extra checks difficult to justify for
every workload. See the [separate routing test](policies.md).

## Why try a different unit?

In the [intact document test](documents.md), two sources of Chinese
text accounted for 298 of 357 errors above 10% for Balanced. One
possible cause is the unit of prediction. Our fast loop scores two
bytes at a time. A typical Han character takes three UTF-8 bytes.
A pair of neighboring characters can cost less than the sum of
their individual costs. A byte pair can split either one.

The [character experiment](../lab/han.rs) asks whether a single bit
per ordered pair can capture enough of that saving. It is private.
It leaves the two candidate methods unchanged.

1. Rank the 4,095 most common basic Han characters in the prior
   calibration. Give unranked characters index zero.
2. [Probe](../lab/han_calibrate.rs) every code point from U+4E00 to
   U+9FFF and each of the 16,769,025 ordered ranked pairs. Surround
   the probes with the same two digits to stabilize leading and
   trailing effects. Record the extra cost above the minimum single
   and one bit when the pair costs less together. No tokenizer runs
   when counting end-user text.
3. On training rows alone, [fit](../lab/han_fit.py) the total count
   from 12 features and an intercept. They include Han frequency,
   isolated extra costs, three ways of counting adjacent savings,
   runs of Han characters, letters, digits, whitespace, punctuation
   and remaining characters. The fit downweights large residuals and
   quantizes each coefficient to 1/4,096 token. A separate fit omits
   the three pair features. Python reconstructs every feature vector
   computed in Rust before fitting.

The ranked set covered 1,010,711 of 1,050,375 Han characters in
the 894,014 calibration texts. The selector accepted 12,927 rows
for each fit. Pair savings were sparse, ranging from 3 of the
16.77 million probes for Mistral Legacy to 31,256 for Kimi.
Every family was regenerated independently and
matched the frozen parameter hashes.

The pair variant adds a 2 MiB bit matrix, 41 KiB of character entries
and 52 bytes for both sets of coefficients per family. The runtime
uses simple integer operations and borrows the original UTF-8. No
array of characters or separate segmentation pass is needed.

## What happens on mixed text?

The selector requires at least 24 bytes, a non-ASCII byte at one of
three probes and Han characters at five of eight positions. It
declines input beginning with the same Han character three times,
leaving repeated strings to the regular shortcut. For long strings
it looks at 128-byte windows adjusted to scalar boundaries. Every
window starts a new run so characters separated by an unsampled
gap cannot form a pair.

If a selected position or sampled character contains kana, or fewer
than half of the sampled bytes are Han characters, the regular rule
handles the text. These checks cannot identify a language
unambiguously. A kanji-only Japanese phrase can pass. Unsampled parts
can contain any script.

| Experiment | Sampling cap | Fallback |
| --- | ---: | --- |
| Solo | 2 KiB, no pair terms | Candidate Fast |
| Pair 512 and 1024 | 512 B or 1 KiB | Candidate Fast |
| Han Fast | 2 KiB | Candidate Fast |
| Han Balanced | 4 KiB | Candidate Balanced |
| Blend | 4 KiB plus regular Balanced | Candidate Balanced |

Blend takes the mean of two integer estimates and rounds a half to
the nearest even number. For a routed input of at most 2 KiB, Han
Fast and Han Balanced are identical.

## Data and checks

The [reading suite](../lab/han_inputs.py) draws full passages and the
first question from each selected paragraph of
[CMRC](https://github.com/ymcui/cmrc2018) and
[JSQuAD](https://github.com/yahoojapan/JGLUE), texts from the two
[C3](https://github.com/nlpdata/c3) development splits and further
Chinese contexts from [LongBench](https://huggingface.co/datasets/zai-org/LongBench).
It excludes earlier inputs and overlapping passages, including the
documents that motivated this experiment. Questions and contexts are
counted separately. The Japanese set checks unwanted routing and is
excluded from the main Chinese comparison.

Accuracy averages the 19 within-family ratios of total absolute error
to total reference tokens. The paired intervals resample article
groups with their retained questions and passages together. C3 items
and LongBench contexts are resampled within each source. Both methods
and all families see the same draws. This measures variation within
this suite. The [energy protocol](energy.md) uses repeated calls on
the same Apple M5 Max.

[Aggregate report](han.json) · [Reproduction](../lab/README.md#han-character-and-pair-estimates)
