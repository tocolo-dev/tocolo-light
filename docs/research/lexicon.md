# Longer phrases in Japanese, Chinese and Korean

**Phrase matching gave the exact token count 94.3% of the time
on 11,568 short commands, up from 56.4% for Selective.** Of
219,792 command and tokenizer combinations, 1,323 were off by
more than one token. Selective missed that often on 12,688.
These figures describe raw requests in a particular domain. The
largest remaining problem is the abrupt change of method at a byte
limit, which matters if someone edits a growing prompt.

## How much did each change help?

The table shows weighted absolute error. For each tokenizer we
divide total absolute error by the number of actual tokens. We
average those percentages equally across 19 tokenizer families.
The first three rows have separate translations of a common
source sample. The last two use earlier source pairs or articles.

| Input | Texts | Selective | Index to 4 | Index to 10 | Mixed to 10 | Fast with phrases to 512 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Japanese commands | 3,817 | 5.300% | 2.428% | 1.428% | 0.961% | 0.884% |
| Chinese commands | 3,818 | 7.265% | 0.746% | 0.664% | 0.545% | 0.437% |
| Korean commands | 3,933 | 4.469% | 0.931% | 0.803% | 0.532% | 0.516% |
| Related Korean sentences | 1,877 | 4.407% | 4.344% | 3.944% | 1.749% | 1.854% |
| Additional Chinese questions | 2,371 | 7.415% | 0.620% | 0.528% | 0.364% | 0.382% |

The mixed rule improved on Selective in all 19 families for all
five groups. The largest family error was 2.83% on the longer
Korean sentences. The paired 95% bootstrap intervals for the drop
on commands were 4.23–4.45 percentage points in Japanese,
6.56–6.88 in Chinese and 3.84–4.04 in Korean. The resampling unit
was the source row. All 19 tokenizers stayed together. The
[full report](lexicon.json) records the 2,000 draws' seed and
uses the article as the unit for Chinese reading questions.

**Longer matches helped Japanese the most.** Moving from four to
ten characters removed about one percentage point on Japanese
commands. Keeping a space with the byte-scored fragment and changing
how initial costs apply to gaps removed another 0.44 points. Broader
routing gained 0.03 points. On Korean sentences those last two
changes together removed 2.19 points. The broader routing alone
accounted for 0.48.

The Fast variant matched the most command counts exactly, at 94.9%.
It still missed by more than one token on 1,380 of them, 57 more
than the mixed variant. None of these five groups triggered the
repeated-run split. The stress tests below measure its effect.

## What if the exact request appeared in training?

We checked all 15,816 inputs against the original 894,014 calibration
texts after normalization. There were no whole-text duplicates.
We also removed 265 cases that appeared as a substring of a longer
training text. On the 3,464 source IDs with all three translations
remaining, the mixed rule had 0.959% error in Japanese, 0.545% in
Chinese and 0.528% in Korean. Restricting each language separately
to unmatched requests longer than the ten-character index gave
1.008%, 0.689% and 0.538%.

Vocabulary hints were helpful, especially on Chinese questions.
Without them the calibration-only version of the mixed rule still
matched 93.3% of the command counts exactly and came within one
token 99.3% of the time. On the matched source IDs its errors were
1.060%, 0.909% and 0.571%. Both versions use measured tokenizer
prices. See the [overlap analysis](lexicon-overlap.json).

## How much does it cost?

The costs below are for the version that separates repeated runs.
The speed column compares that version to regular Tocolo. The
rightmost column counts the timed families that individually met
both the 10× speed and 5% error targets.

| Input | Selective, ns | Separate runs, ns | CPU J per million | Speed | On target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Japanese commands | 32.4 | 43.3 | 0.287 | 29.3× | 5/6 |
| Chinese commands | 26.3 | 24.2 | 0.175 | 34.4× | 5/6 |
| Korean commands | 29.1 | 70.9 | 0.484 | 7.7× | 0/6 |
| Related Korean sentences | 57.9 | 238.0 | 1.566 | 10.7× | 4/6 |
| Additional Chinese questions | 37.0 | 40.2 | 0.282 | 30.8× | 4/6 |
| Japanese conversation | 89.4 | 348.2 | 2.418 | 17.7× | 4/6 |
| Chinese with separators | 56.0 | 219.2 | 1.522 | 13.4× | 4/6 |
| Everyday text | 199.6 | 275.7 | 1.939 | 18.9× | 6/6 |

The timed families were o200k, Gemma 4, Llama 4, Qwen 4, Mistral
Legacy and MiniMax. The first four also appear in the other timing
studies. The last two help test a fixed initial cost and common
phrase endings with many possible matches. The error table above
covers all 19 families.

Times and energy are medians across the six families. Each comparison
pairs measurements within the same family before taking the median.
Each of three processes ran five warm rounds targeting 100 ms
per method on an Apple M5 Max. Inputs were borrowed Rust
strings and tables were already loaded. This excludes process startup,
file access and conversion from other languages. CPU energy is the
macOS estimate attributed to the worker process. It excludes the rest
of the computer.

On Japanese commands the reverse trie took 44.9 ns per call compared
with 66.1 ns for the lists. On MiniMax alone the speed ratio was
3.03×. Both produced the same counts on all inputs. The extra 64 KiB
shortcut helped Mistral Legacy meet the goal on Chinese commands.
Korean commands rarely qualified for the three-byte loop because
3,909 of the 3,933 contained spaces. A follow-up tests an equivalent
path for [Hangul with spaces](hangul.md).

## Why look farther back?

The [four-character experiment](kana.md) had two large residual
errors on short Japanese text. The table often missed longer
expressions. One reference tokenizer also appeared to charge a
fixed cost near the beginning of a request. A third concern was
Korean. A count that splits the input at every space loses any
discount spanning a space. We tried all three changes while keeping
an ordinary [Selective estimate](selective.md) as the fallback.

## One pair at a time

The [Rust estimator](../lab/lexicon.rs) keeps the best total saving
up to each of the last 10 characters. Suppose AB saves one token,
BC saves one, and ABC saves three. At C the algorithm takes the
saving for ABC. It cannot take AB and BC together because that would
count B twice. The final result is the sum of isolated prices minus
the best total saving, plus any initial cost and the price of gaps.

Checking every possible substring of up to ten characters would be
expensive. Instead we start at the last two characters.

1. Every supported character has a compact number. Use the last
   character to look up a row offset and add the previous character's
   number to get the position. An entry holds the row number, the
   pair saving, a range of possible longer matches and a 16-bit mask.
2. If the row number matches, the pair saving applies. The
   [offline builder](../lab/lexicon_fit.py) places every pair at a
   unique position. Empty positions and entries for another row
   contribute zero.
3. Each longer phrase marks one bit, selected by the low four bits
   of the character just before the final pair. If the bit is clear,
   skip all longer comparisons. A set bit only permits a check.
4. Compare the full prefix against the recent input. Each of eight
   preceding characters uses 15 bits, leaving eight bits for length
   and saving in a 128-bit record. Only complete matches earn the
   discount. An unfiltered implementation tests all extensions and
   must return the same count.

The 32,708 character numbers cover the [earlier alphabet](kana.md),
all precomposed Hangul syllables and the ordinary space. A longer
discount is unnecessary if disjoint proper substrings already save
as much. The [independent check](../lab/lexicon_report.py) tests
every packed entry and computes the minimum cost over literal
substrings from the full list **before** that simplification.

## Can we skip the lists?

Common endings on MiniMax had as many as 288 possible extensions.
A mask helps when a character cannot be part of a match. When it
can, the original loop still visits every entry sharing that ending.

The [reverse trie](../lab/lexicon_trie.py) stores the same discounts
and one transition for each distinct suffix. The final character
selects a row. Each successive character to the left selects one
position in the row. A valid transition carries its parent's number,
the discount, the next offset and a mask of possible preceding
characters. A state can have no discount of its own and still lead
to a longer match. After at most nine transitions there is no
further match to check. The answer must agree with the list version.

For inputs with only supported three-byte UTF-8 characters, we can
also work directly with triples of bytes. Each leading byte is
checked before the next step. An unexpected width or an unsupported
character sends the input to the ordinary loop. This shortcut
does not apply to a Korean sentence containing ASCII spaces.

One tokenizer, Mistral Legacy, has just three discounts made
entirely of script characters. With at most 64 distinct final pairs
of script characters, a setup pass builds an extra 64 KiB table.
Each entry says how much the character costs and whether it can
appear on either side of such a pair. This includes pairs that
could end a longer match even if the pair itself saves nothing.
The fast loop adds prices two characters at a time. If it sees a
possible match, an aligned pair of identical characters, a different
UTF-8 width or an unsupported character, the ordinary algorithm
decides. A run of four identical characters always contains at least
one aligned pair. This check can do unnecessary work on a false
alarm. It cannot drop a real discount or bypass the run rule.

## How we chose the phrases

* **Calibration** retains the earlier observed and synthetic probes.
  It adds fragments with Hangul or spaces from the same training
  texts, and five- to ten-character fragments seen at least three
  times. Only the original 894,014 texts supply frequencies.
* **Index** adds candidate strings proposed by the selected
  tokenizer's ordinary decoded vocabulary. We keep only complete
  supported strings of two through ten characters and independently
  probe their costs. Runtime scoring uses no tokenizer ranks, merge
  ordering or tokenization library. This comparison tests how much
  a tokenizer-informed shortlist can help. The proposals give it
  extra information that the calibration-only rule did not use.

During preparation, the pinned counter prices each character and
candidate between two fixed digits. Earlier Han prices determine
the cost of the guard digits. For each family, the median difference
between isolated and guarded script character costs gives an
initial charge. The only nonzero one here is one token for Mistral
Legacy. A gap outside the alphabet uses Selective. The first version
deducts an initial charge from each gap. In the mixed version, we
keep the full estimated gap price. A heuristic can return a smaller
number than the exact price of an isolated fragment. Automatically
subtracting a token at every such boundary can compound the error.
No discount spans a gap.

Inputs must have 6 to 4,096 UTF-8 bytes, at least two script
characters and a match to a supported script at the first, middle
or last byte. At least three quarters of the bytes after excluding
ordinary spaces must have character prices. Spaces may account for
at most half the bytes. Four identical consecutive characters send
the whole input to Selective. The short variant caps the route at
512 bytes. The mixed versions move the space immediately before
an unsupported character into the uncovered span. This lets the
byte rule see the start of an English word. The wider rule also
checks both quarter points and reduces the coverage requirement
from three quarters to half. All variants operate on borrowed text
on a single thread.

## What happens at a repeated separator?

Sending the entire input to Selective loses phrase matches on
both sides of a long run. The **separated** version changes that
fallback. After a script probe and at least two script characters,
it finds every maximal run of at least four equal characters. It
prices each run with the byte estimator and treats the remaining
pieces as separate inputs to the mixed rule. The starting charge
applies at most once to the whole request. All splits occur on
UTF-8 character boundaries, even for supplementary characters.

Two shorter versions only try this algorithm on inputs of at most
512 UTF-8 bytes. One uses Fast and the other uses Selective for
uncovered text, runs and any input outside the limit. The limit
applies to the whole string. Neither version truncates the request
to its first 512 bytes.

On the [earlier separator test](guard.md), 2,051 of 2,366
strings triggered the split. Error fell from 7.87% to 1.92%.
On 1,440 additional synthetic examples below, the corresponding
figures were 6.36% and 1.42%. The split helped 12,106 counts
and hurt 2,015. All 19 families stayed under 5% for the full
set. Some missed the goal for spaces, line breaks and alternating
marks when evaluated separately. An alternating pair never
triggered the repeated-run change on its own.

## Checking changes at both limits

We made a [separate synthetic check](../lab/lexicon_edges.py)
from the reserved commands. Each of the three languages supplies
480 examples of formatting and 48 lists per byte limit. The
formatting examples join two commands with a run at the front,
between the commands, at the end or in two places. They cover
dashes, spaces, line breaks, digits, punctuation, an emoji, a
script character and an alternating pair. The lengths are 3, 4,
9, 31 and 64 characters. The alternating pair checks the case
where many separators appear without a long run of identical
characters.

The lists draw commands with replacement and join them with line
breaks. We cut each list to one byte below the limit, filling
any incomplete final character with ASCII punctuation. We then
append one ASCII letter at a time. Each list contributes four
versions and three edits. Only the middle edit crosses the limit.
The quantity we measure is the absolute difference between the
change in the estimate and the change in the exact count.
The exact count itself can decrease when an extra letter allows
a new token merge.

These 2,592 synthetic inputs reuse source strings and are
excluded from the main study. The [edge results](lexicon-edges.json)
keep the three languages and the two limits separate.

**A small error in the total can still give a poor live update.**
For 144 lists and 19 tokenizers the exact change at each threshold
was at most one token in magnitude. A hard switch produced some
large changes. The table reports errors in the change, in tokens.

| Byte limit crossed | Rule | Mean absolute | 95th percentile | Largest | Over five tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| 512 | Short Selective with phrases | 3.75 | 9 | 16 | 650 / 2,736 |
| 512 | Separate runs through 4 KiB | 0.06 | 1 | 1 | 0 / 2,736 |
| 4,096 | Selective | 10.16 | 23 | 33 | 1,773 / 2,736 |
| 4,096 | Separate runs through 4 KiB | 15.85 | 41 | 83 | 2,055 / 2,736 |
| 4,096 | Balanced | 0.32 | 1 | 2 | 0 / 2,736 |

A handoff exactly at a fixed size is a poor choice for a live
counter. For append-only text the [incremental session](stream.md)
already keeps a running sum. We tested a separate [sampling
experiment](grid.md) for applications that receive a whole string
on each call.

## Evidence and limits

The earlier commands, conversations and sentences are validation
data. The model choices were informed by those results. The new
[commands](https://github.com/alexa/massive) use a common sample of
4,096 source IDs per language before duplicate and overlap checks.
Although the dataset calls this partition training data, **we
excluded the 1,536 IDs previously selected for Light training in
every language** before drawing the sample. This tests additional
requests in a familiar domain. The two related groups use the other
[Korean sentence](field.md) in a pair and new questions about
[Chinese passages](han.md) used in earlier studies. Keep them
separate from the comparison of commands.

Only aggregate reports, source and digests are checked in. The
tokenizer-derived proposals and reversible indices remain private
build products under `target/`. The public crate, bindings and local
Selective archives are unchanged. Any release containing derived
tables would need a separate review of the source terms.

[List sizes](../lab/lexicon_parameters.json) · [Trie sizes](../lab/lexicon_trie_parameters.json) · [Measurements](lexicon.json) · [Overlap checks](lexicon-overlap.json) · [Reproduction](../lab/POLICY.md#check-longer-phrases)
