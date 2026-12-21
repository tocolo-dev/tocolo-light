# Can we recognize common token pieces?

A compact dictionary learned from calibration works particularly well on short
requests. On 44,911 new inputs, a forward scan through **64 UTF-8 bytes**
and Corrected above that length had **3.33% weighted error**. The worst
family average was 3.89%. On requests shorter than 20 tokens it missed by
0.33 tokens on average. **94.2%** of these requests were within one token.

## How it works

[Corrected](world.md) can add up local estimates two bytes at a time in any
order. The new method walks forward. If the longest familiar piece at the
current position is five bytes, charge one token and advance five bytes.
If no piece matches, charge one and advance one byte. A reverse scan follows
the same rule from the other end. Neither scan needs token IDs or merge ranks.
The methods can make different mistakes from a tokenizer that merges in
priority order, applies normalization or splits words first.

We built a trie, a tree of byte prefixes, from contiguous pieces between
known token starts in the 703,769 calibration texts. We kept pieces between
2 and 64 bytes. Starts can fall inside UTF-8 characters. The first two bytes
select a state. Each additional byte selects the next state from a flat array.
A failed match returns to the last complete piece. The Rust loop uses borrowed
slices with no heap allocation. Repeated inputs use the existing run handler.

We discarded rows without reliable byte alignment for each family. Mistral
Legacy had no aligned rows and uses Corrected throughout. For the other
18 families we observed between 76,836 and 222,882 distinct pieces per
family, occupying **0.79 to 2.06 MiB** per forward table, or **25.89 MiB**
across all 18. A hybrid also needs the tables for its longer text path.
The forward and reverse tables contain actual byte sequences from calibration.
They stay in the ignored lab directory. Redistributing such a table calls for
a separate source and license review.

## How the tradeoff changes with the cutoff

| Method | Error | ns per text | CPU J per million | Slowest family speedup | Median speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 5.28% | 38 | 0.289 | 37.1× | 46.9× |
| Corrected | 3.98% | 63 | 0.468 | 22.4× | 28.8× |
| Corrected, both alignments through 4 KiB | 3.79% | 98 | 0.751 | 14.4× | 18.1× |
| Forward through 32 B | 3.77% | 78 | 0.555 | 18.0× | 23.0× |
| **Forward through 64 B** | **3.33%** | **118** | **0.748** | **11.8×** | **15.2×** |
| Forward through 128 B | 3.04% | 164 | 0.952 | 8.5× | 10.9× |
| Forward through 256 B | 2.87% | 205 | 1.124 | 6.8× | 8.7× |
| All forward | 1.47% | 522 | 2.583 | 2.7× | 3.5× |
| All reverse | 1.43% | 536 | 2.621 | 2.6× | 3.4× |
| Tocolo sampled | 0% on timed families | 1,831 | 11.382 | 0.97× | 0.98× |
| Tocolo regular | 0% | 1,794 | 11.225 | 1× | 1× |

Errors are absolute token misses divided by all reference tokens within
each of 19 families, then averaged equally across families. The last column
uses the median of paired ratios. Times and CPU energy are medians over
o200k, Gemma 4, Llama 4 and Qwen 4. A microjoule per call is a joule per
million calls. Three processes ran five rotated trials apiece targeting
100 ms per trial on one M5 Max. [CPU energy](energy.md) is task accounting
including worker threads. All methods use prepared strings and resolved
families. Startup, model switching and conversions are separate costs.

The unbounded scans are controls. A greedy walk has to discover the end of
one piece before it can start the next. It also reads the entire input.
Corrected can issue independent table lookups and samples large strings.
The hybrid uses the dictionary on the entire input only when the string
is at or below the specified cutoff. It switches the entire counting method
above that threshold, so appending a byte may cause a discontinuity.
The 64-byte switch selected the new scan on 26,268 of the 44,911 inputs.
It took 1/15 of regular Tocolo's estimated CPU energy at the median.
On the earlier mixed and application sets, the slowest of the four timed
families still cleared 10× at this cutoff. The 128-byte cutoff fell to
7.6× on applications.

## Results by workload

| New inputs | Texts | Bytes ÷ 4 | Corrected | Through 64 B | Through 128 B | All forward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Localized commands | 25,679 | 34.62% | 5.43% | 3.09% | 2.21% | 1.97% |
| English intents | 5,479 | 18.77% | 4.70% | 1.07% | 0.65% | 0.65% |
| Prompts | 4,451 | 21.23% | 4.31% | 3.67% | 2.74% | 1.29% |
| Replies | 7,377 | 21.24% | 3.51% | 3.49% | 3.45% | 1.29% |
| Programming tasks | 969 | 24.89% | 3.18% | 2.60% | 0.79% | 0.63% |
| Python solutions | 956 | 28.89% | 4.63% | 4.59% | 4.48% | 3.86% |

The 64-byte rule helped most on short commands. It did little for replies
and Python solutions. At 20 reference tokens or more, 75.4% of estimates
landed within 5% using 64 bytes. Increasing the cutoff to 128 bytes raised
that to 79.7%, while full forward scanning reached 92.0%. Below 20 tokens,
the share within one token rose from 86.0% for Corrected to 94.2%, 97.0%
and 97.2%, respectively. Use exact counting near a hard cap.

| Tokenizer | Corrected | Through 64 B | Through 128 B | All forward |
| --- | ---: | ---: | ---: | ---: |
| GPT-5.5 / o200k | 4.69% | 3.82% | 3.37% | 1.34% |
| Gemma 4 | 4.53% | 3.71% | 3.27% | 1.16% |
| Llama 4 | 4.71% | 3.86% | 3.45% | 1.56% |
| Qwen 4 | 4.61% | 3.84% | 3.45% | 1.54% |
| Worst across all 19 families | 4.72% | 3.89% | 3.52% | 2.91% |

The 64-byte rule brought 49 of 51 command locales below 5% mean weighted
error. Russian had 7.82%. The 128-byte rule brought all 51 below 5%.
For individual texts of at least 20 tokens, the 64-byte rule had a mean
family 99th percentile miss of 17.15%. It underestimated by more than
10% on 2.20% of these texts. A reply containing 330 nonbreaking spaces
was estimated at 435 tokens against 118 for Llama 4. One Vietnamese
command with decomposed accents got a Qwen 3 estimate of 25 against 8.

The reverse direction had 1.43% weighted error on the request set. Taking
the smaller of the two greedy counts reached 1.32%, with a mean signed bias
of −0.11%. We did not see a universal advantage. On the mixed validation set
forward alone beat the minimum, and on Wikipedia paragraphs a blend with
Corrected was more accurate. The [aggregate results](pieces.json) include
the arithmetic controls, each individual family and the earlier validation
sets. No changes were made to the regular Tocolo project or to Light's
existing estimators.

## What was held out

The [application test](four.md) became validation. We compared the
approaches and saved validation results and fingerprints before scoring the
next set. It included a second group of 512 [MASSIVE](https://github.com/alexa/massive)
test IDs across 51 locales, [CLINC150](https://github.com/clinc/oos-eval/blob/master/data/data_full.json)
test and out-of-scope utterances, programming problems and solutions from
[MBPP](https://github.com/google-research/google-research/blob/master/mbpp/mbpp.jsonl),
and 12,000 reviewed messages sampled from a different
[OpenAssistant file](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/main/data).
The upstream OpenAssistant file is named train. No input from that file
was used for fitting here. Exclusions removed 562 blank or duplicate texts
and 87 with overlapping passages. The new set includes shared sources and
translated commands, so individual rows do not represent independent draws
from all possible workloads. All 853,309 raw-text counts agreed with
independent tiktoken or Hugging Face tokenizers runs.
[Reproduce the experiment](../lab/README.md#recognizing-pieces-on-short-inputs).
