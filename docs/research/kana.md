# Short Japanese and Chinese text with the same scoring rule

**The new rule nearly halved error on Japanese commands.** Its
weighted error was 2.86%, down from 5.17% with Selective. On Chinese
commands, the [earlier rule](phrases.md) was better. We kept a
version that uses the new one only when it sees kana.

## How often was the estimate right?

Each column uses all 19 tokenizer families. We divided the sum of
absolute errors by the sum of reference counts within a family and
then averaged the 19 percentages. The last column counts how often
the combined rule got the individual answer exactly right.

| Inputs | Texts | Characters ÷ 4 | Selective | Previous phrase rule | Expanded | Combined | Exact with combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Japanese commands | 1,478 | 56.82% | 5.17% | 5.15% | 2.86% | 2.86% | 75.4% |
| Chinese commands | 1,480 | 57.93% | 7.15% | 0.88% | 2.45% | 0.88% | 94.9% |
| Japanese conversation turns | 75 | 61.69% | 3.62% | 3.53% | 2.77% | 2.77% | 41.0% |
| Questions on earlier Japanese passages | 3,285 | 63.41% | 5.30% | 5.30% | 1.85% | 1.85% | 71.6% |
| Related Japanese sentences | 1,867 | 62.66% | 4.35% | 4.34% | 3.06% | 3.06% | 35.9% |
| Related Chinese sentences | 1,709 | 64.46% | 5.06% | 3.26% | 3.55% | 3.26% | 40.6% |

On Japanese commands the combined rule improved 18 families
relative to the previous phrase rule. The mean reduction was 2.29
percentage points, with a paired 95% interval of 2.07 to 2.51.
The result changed little when we restricted the discounts to
phrases seen in calibration. Expanded improved by 0.019 percentage
points over Observed. Reducing the number of slots by a factor of
four raised error to 3.79%. Taking only inputs with every character
covered and falling back otherwise gave 2.78% on these commands
but 2.84% on the questions, versus 1.85% for Expanded.

There are exceptions. On Japanese commands, Mistral Legacy went
from 2.25% with Selective to 5.33% with the combined method. MiniMax
improved from 9.48% to 8.04% and still missed the target. The
conversation test, just 17 trees, got worse on MiniMax. The
[longer phrase experiment](lexicon.md) investigates the role of
the initial token and the four-character limit.

Most commands have fewer than 20 tokens. In that range, a miss
of one token is already larger than 5%. The combined rule landed
within one token for 97.0% of these Japanese estimates and 99.6%
of the Chinese ones.

## Could these be familiar phrases?

The [substring check](../lab/kana_overlap.py) removed 39 Japanese
and 29 Chinese commands that occurred inside calibration texts.
After also requiring more than four characters, 1,430 Japanese and
1,377 Chinese commands remained. The combined rule had 2.87% and
0.90% error respectively.

We then required at least one four-character sequence within
the supported alphabet and excluded the whole input if **any**
such sequence appeared in calibration. Only 62 Japanese and
406 Chinese commands survived. On these, the combined rule had
2.26% and 1.09% error. Selective had 7.68% and 8.45%. The filter
can change the difficulty and leaves a particularly small Japanese
subset. Shorter sequences and synthetic probes can still match.

[Overlap results](kana-overlap.json) include every group with a
nonempty subset. In total, independent token counts agreed with
the pinned reference on all 187,986 text and tokenizer combinations.

## What did the second rule cost?

The combined version can do two passes on text that contains
ideographs but no kana. It spends 85.9 ns on the Chinese commands
and returns the same result that the previous rule gave in 42.9 ns.
The extra pass brings its median speedup below 10× on both Chinese
groups. Expanded alone stayed above 16× on all six groups when
comparing medians. Some individual tokenizers were much slower.

| New requests and related texts | Selective ns | Expanded ns | Combined ns | Combined CPU J per million | Regular ns | Combined speed | On target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Japanese commands | 29.8 | 56.7 | 58.5 | 0.400 | 1,220 | 20.9× | 2/4 |
| Chinese commands | 24.5 | 39.7 | 85.9 | 0.573 | 812 | 9.43× | 1/4 |
| Japanese turns | 90.7 | 371.4 | 379.9 | 2.664 | 6,241 | 16.4× | 2/4 |
| Japanese questions | 47.8 | 102.7 | 105.1 | 0.710 | 2,404 | 22.9× | 3/4 |
| Related Japanese sentences | 55.6 | 197.5 | 202.4 | 1.377 | 4,518 | 22.4× | 3/4 |
| Related Chinese sentences | 63.1 | 148.0 | 358.5 | 2.323 | 2,940 | 8.19× | 0/4 |

The timing comparison covers o200k, Gemma 4, Llama 4 and Qwen 4.
The last column counts how many of the four reached 10× speed
relative to regular Tocolo and at most 5% weighted error on the
same inputs. With the combined rule on Japanese commands, the
slowest family reached 6.37×.

Times, [estimated process CPU energy](energy.md) and within-family
speed ratios are separate medians across the four families after
three processes with five rounds each. Use
`python3 lab/scorecard.py --test requests-ja --all-methods` to
see the controls and error on the timed families.

## Why try this?

On an earlier set of [short commands](phrases.md) the improvement
was large in Chinese and tiny in Japanese. The earlier experiment
intentionally bypassed text containing kana. We tested a simpler
alternative that recognizes kana and kanji together. The same
scoring rule also handles Chinese text.

## One price per character and a few discounts

The new [Rust loop](../lab/kana.rs) starts with a price for each
character. It remembers the best discount up to each of the four
preceding positions. The discount for a matching phrase can be
combined with any earlier discounts that do not overlap it. A
lookup uses 15 bits per character and checks the entire key. In a
64-bit slot the high four bits hold the amount saved. There is no
per-request allocation, statistical fit of final counts, dense
matrix of pairs or token list.

The [offline builder](../lab/kana_fit.py) probes isolated character
prices and two- to four-character fragments using the regular
tokenizer with fixed digit neighbors. It subtracts the cost of
those neighbors, flooring negative differences at zero. Prices for
the basic Han range have to match the previous calibration exactly.

* **Observed** uses only the contiguous fragments seen in the
  894,014 earlier training examples.
* **Expanded** also covers pairs involving kana with other kana,
  common ideographs or selected punctuation. We also probe triples
  drawn entirely from the first 86 hiragana or the first 86 katakana
  beginning at U+3041 and U+30A1, respectively. Finally we include
  earlier single-token savings on pairs of frequent ideographs.
* **Small** keeps the same sources as Expanded and uses one quarter
  as many slots.

We discard a discount when combinations of shorter discounts can
already save as much within that span. Competition for the same
slot is resolved by the extra saving times calibration frequency.
Ties prefer the greater additional saving and then the smaller key.
A displaced entry is a miss. Some shorter discounts may themselves
be displaced. The rule can approximate how much merging characters
helps, but actual tokenizers can make different choices.

## Which path runs?

An input of six to 4,096 bytes is eligible for a scan when the first,
middle or last byte belongs to a basic Han character or kana. We
require at least two such characters and 75% coverage by bytes in
the supported alphabet, which also includes several punctuation
ranges. Four identical consecutive scalars send the entire input
to the prior estimate. Eligibility depends on the contents of the
text. The caller supplies no language tag.

Expanded prices unsupported stretches separately with ordinary
[Selective](selective.md). Discounts stop at the ends of those
stretches. Pure requires every character to be in the table.
Compact applies Expanded only up to 512 bytes. All these variants
use Selective for ineligible inputs. The Kana variant requires kana
and otherwise uses the earlier [one-total method](phrases.md).
The ordinary Fast, Balanced and Selective builds stay unchanged.

## What counts as new evidence?

The [earlier sets](phrases.md) are validation. New groups were
reserved independently. The duplicate and passage checks include
previous calibration and test data.

* [MASSIVE](https://github.com/alexa/massive) supplies previously
  unused Japanese and Chinese commands from its development split.
  Earlier experiments used its test split. The same source IDs are
  selected in each language before filtering.
* [OpenAssistant](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/main/data)
  supplies Japanese turns outside the earlier sampled conversation
  trees. We also drop trees containing a Chinese turn.
* For a related check we take previously unused questions about
  the [JSQuAD passages](han.md) that appeared in the reading study.
* A second related check uses the other sentence in each Chinese
  and Japanese [PAWS-X pair](field.md). Many pairs describe
  similar material. We report these results separately.

Each input is raw text through 4,096 bytes. The mean gives equal
weight to each tokenizer family. We resample groups by command,
conversation tree, article or source pair for paired intervals.
The [independent scorer](../lab/kana_report.py) checks all
matches by trying literal substrings and minimizing total price
over every partition. A separate earlier worker scores the
intervening stretches. Timings are for four representative
tokenizers with ready Rust counters on one Apple M5 Max.

[Fit summary](../lab/kana_parameters.json) · [Results](kana.json) · [Reproduction](../lab/POLICY.md#check-kana-and-kanji-together)
