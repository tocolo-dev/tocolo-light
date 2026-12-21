# Counting short phrases without segmenting a whole request

**On 1,849 new Chinese commands, one total for phrase discounts
brought weighted error down to 0.98%.** Plain Selective was at
7.20%, and adding the earlier script checks brought it to 6.03%.
On the separate Japanese commands the improvement was only 0.01
percentage points. We reject kana to keep the Chinese scoring rules
from affecting most Japanese inputs.

## How well does this work on new inputs?

Each result is the mean of the weighted errors of 19 tokenizer
families. Within a family, sum the absolute misses and divide by
actual tokens. The percentages in each row use exactly the same
texts and reference counts as every other row in the column.

| Estimate | Chinese commands | Chinese questions | Chinese conversations | Japanese commands |
| --- | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 28.48% | 24.06% | 22.03% | 28.72% |
| Characters ÷ 4 | 58.50% | 58.94% | 58.02% | 56.67% |
| Fast | 7.65% | 8.89% | 5.37% | 6.36% |
| Balanced | 7.20% | 8.43% | 3.95% | 5.18% |
| Selective | 7.20% | 8.44% | 5.35% | 5.20% |
| Selective with script checks | 6.03% | 7.06% | 4.30% | 5.20% |
| Two characters | 5.25% | 6.94% | 4.22% | 5.19% |
| Up to three | 1.71% | 2.68% | 3.59% | 5.19% |
| Up to four | 1.04% | 1.98% | 3.56% | 5.19% |
| **One total for up to four** | **0.98%** | **2.00%** | **3.59%** | **5.19%** |
| Brief to 128 bytes | 0.99% | 2.02% | 5.13% | 5.19% |
| Brief to 512 bytes | 0.98% | 2.00% | 4.91% | 5.19% |

The jump from two to three characters made the biggest difference
on the Chinese commands and questions. A fourth character helped
there too. Going from three to four changed the conversation result
by just 0.03 percentage points. The short cutoff lost ground on this
last group. The Japanese control saw only seven out of 1,857 texts
take the new path.

| One total vs script checks | Texts | Families improved | Families at or below 5% | Improvement in points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chinese commands | 1,849 | 19/19 | 19/19 | 5.05 | 4.80–5.29 |
| Chinese questions | 2,890 | 19/19 | 18/19 | 5.07 | 4.84–5.29 |
| Chinese conversations | 589 | 18/19 | 14/19 | 0.70 | 0.48–0.93 |
| Japanese commands | 1,857 | 17/19 | 11/19 | 0.01 | 0.001–0.022 |

A lower mean can mask individual regressions. On Chinese commands
the one-total score improved 10,988 estimates and worsened 419.
On the conversations it improved 4,296 and worsened 1,867. Those
589 turns came from only 94 conversation trees. Kimi reached
7.46% error on that group and 5.29% on the questions. On Japanese
commands MiniMax reached 9.59%. Average accuracy does not guarantee
a reliable decision at a [hard token limit](budgets.md).

## Were the commands already in the training material?

The duplicate screen found no complete normalized calibration record
equal to any of the 7,185 new inputs. Short commands can still appear
inside longer examples. We ran an [additional check](../lab/phrase_overlap.py)
after seeing the result. It looked for each whole input as a substring
of each of the 894,014 normalized training records.

We found 48 of the Chinese commands inside longer examples. Excluding
them changed the one-total score from 0.984% to 0.989%. We then also
excluded commands of four characters or fewer, since a single entry
could cover one of those in full. The remaining **1,719 commands**
averaged **0.997%** weighted error. The count matched exactly for
30,690 of 32,661 text and tokenizer combinations. All 19 families
remained under 5%. This still allows reuse of short fragments within
a new input, which is how the estimator works.

The same exclusions left 2,875 questions at 2.00% error and 572
conversation turns at 3.59%. [Substring results](phrase-overlap.json).

## How much work did this add?

The accuracy tables above cover 19 families. The timing pass covers
four. Each cell below gives **nanoseconds per call** followed by
**estimated CPU joules per million calls**. They are medians across
the four families in the same run.

| Method | Chinese commands | Questions | Conversations | Everyday validation |
| --- | ---: | ---: | ---: | ---: |
| Selective | 25 / 0.187 | 27 / 0.199 | 166 / 1.235 | 210 / 1.434 |
| Selective with script checks | 32 / 0.234 | 36 / 0.259 | 327 / 2.164 | 275 / 1.698 |
| Up to four characters | 55 / 0.377 | 61 / 0.410 | 955 / 5.840 | 408 / 2.415 |
| One total, direct | 44 / 0.285 | 50 / 0.326 | 744 / 4.700 | 371 / 2.233 |
| One total, indexed | 31 / 0.205 | 44 / 0.293 | 927 / 5.517 | 400 / 2.413 |
| Brief to 512 bytes | 43 / 0.285 | 49 / 0.322 | 257 / 1.768 | 237 / 1.510 |
| Regular Tocolo | 883 / 5.259 | 928 / 5.692 | 14,963 / 85.781 | 6,189 / 33.528 |

The index helped most on Chinese commands. The median speed ratio
was **29.7×** relative to regular Tocolo. Gemma 4 reached only 7.56×.
That fast reference also kept the new method below 10× on the
questions and conversations. The index was slower than the simpler
recurrence on conversations in all four families. The same answers
can have different costs depending on input length and family.

On ordinary mixed use, Brief to 512 bytes reached both targets on
all four timed families but improved mean weighted error across
all 19 by just 0.05 percentage points. It cost an extra 27 ns per
call and 0.076 CPU joules per million at the median. This is a
useful option to investigate for workloads with short Chinese text.
It remains outside the [Selective build](selective.md).

Use `python3 lab/scorecard.py --test commands-zh --relative selective`
to compare the same four families on time, error and energy.

## The idea

One-bit [character pairs](han.md) were useful on longer texts.
On 2,022 short Chinese sentences the [stricter route](guard.md)
still averaged just over 5% weighted error. Losing even one token
matters on short texts. A pair can save more than one token, and
a longer expression can be cheaper than any of its parts.

The [Rust experiment](../lab/phrase.rs) asks two questions at
each Han character. What would it cost on its own? How much could
we save by combining it with one, two or three earlier characters?
It does not need to output a list of tokens. It only remembers
the best savings up to each of the previous four positions.

Suppose the first and second characters save one together, the second
and third also save one, and all three together save two. Both pairs
use the middle character, so we can only take one of them. The
three-character match is worth two. The recurrence compares the
saving for skipping this position with each match plus the best
saving ending **before** that match. It can replace a previous
decision. Punctuation and other scripts break the sequence.

## Getting the costs

* Start with the existing [calibration](han.md). Generate only
  contiguous runs of two, three and four basic Han characters from
  those training rows. None of the comparison texts enter these
  probes or the regression.
* Count each distinct fragment once per family using the pinned
  reference, with the same two numeric neighbors as before. Remove
  the fixed cost of those neighbors. Compare the result with isolated
  character costs and the best possible set of the old pair discounts.
* Store a positive improvement in a compact table. Each eight-byte
  slot holds a 60-bit key and a four-bit total saving. The key
  identifies the characters exactly. When keys compete for a slot,
  keep the largest expected benefit using calibration occurrences
  multiplied by the extra saving. Ties favor the smaller key.
  Always check the key at runtime. Displaced entries fall back to
  the earlier evidence.
* Compute three features from the best additional savings for two,
  three and four characters. Include a separate adjustment for
  punctuation costs in three Unicode ranges. Fit the earlier
  robust regression on eligible calibration rows with no long
  repetitions. Each of the three models has 16 inputs and an
  intercept, quantized to 1/4,096 of a token. Recalculate the
  weights using only the permitted widths for each variant.

The dictionary adds 1 MiB per family. The punctuation adjustments add
272 bytes and all three coefficient sets together take 102 bytes.
The counting path is safe, single-threaded Rust. It allocates no
per-request memory on the heap.

The 1,887,997 calibration fragments included 1,151,399 distinct
strings. The number of stored discounts ranged from zero for
Mistral Legacy to 33,435 for Kimi. In between, o200k stored 2,462
and Qwen 4 stored 29,893. The regression used 12,575 texts in each
family. We checked all 13,227 feature rows without kana against an
independent calculation per family. Two complete runs produced
identical parameter files.

## Can one running total replace three?

The first implementation keeps separate totals for widths two, three
and four because it assigns different weights to the improvement at
each width. The [simpler fit](../lab/phrase_pack.py) gives one weight
to the total discount and drops two features about overlapping pairs.
It uses one recurrence and a new set of 17 fixed-point coefficients.
The [Rust loop](../lab/packed_phrase.rs) gets a character's price,
rank, script and associated flags from one table. Building this
512 KiB cache at initialization removes work from the count itself.

We tested two implementations of this score.

* **Single phrase score** checks an existing pair bit and up to three exact keys in
  the original table. The CPU can have more than one read in flight.
* **Indexed** starts from the last pair of characters. At build time
  it discards any longer match that cannot beat the best use of
  shorter matches within its span. The replacement occupies a subset
  of the same positions, so it remains valid in a longer string.
  The extra 1 MiB index encodes the pair, an optional prefix and
  both discounts. An odd multiplier scrambles the 30-bit pair key.
  The 17 address bits and 15 tag bits preserve the entire result.
  Two different keys cannot pass the same test. Competing entries
  or multiple promising extensions may still require a full lookup.

The [parity check](../lab/phrase_parity.py) runs both on all 1,151,399
calibration keys and on 8,204 additional cases with overlaps, repeated
runs, embedded NULs, mixed scripts and byte limits. The implementations
gave the same answer in all 19 families. The comparison exercises
the index. It does not use those keys to estimate out-of-sample error.

## Which texts take this path?

For inputs between six and 4,096 bytes we check the scalar containing
the first, middle and last byte. At least one must be a basic Han
character. The scan rejects kana. It requires at least two Han
characters and at least 75% Han coverage by bytes to use the phrase
score on ordinary strings.

On a candidate with at least two Han characters and a run of four
or more identical scalars, the splitting variant scores those runs
separately with the detailed byte scorer. It applies the same
coverage rule to the pieces between runs. The earlier byte score
handles any piece that does not qualify. This is a bounded second
scan and can lose token merges at the new boundaries.

The fallback for a whole text remains [Selective with script checks](guard.md).
We also tried limiting the new path to 128 or 512 bytes, and
disabling run splitting in the new path. Whole texts above each
cutoff keep the previous count. Some Japanese phrases contain
only Han characters. Eligibility is a heuristic about the contents
of the string, independent of language labels.

The **Brief** alternatives use the direct, single-score recurrence
on eligible inputs up to 128 or 512 bytes. They go straight to plain
[Selective](selective.md) otherwise. This measures the cost of adding
phrase handling to an existing estimator without asking longer texts
to pay for the extra script checks. The developer benchmark includes
all the alternatives. The normal Rust crate and the Selective archives
retain their existing behavior.

## Checks on the earlier inputs

| On earlier inputs | Chinese sentences | Inserted separators | Everyday | Chinese reading |
| --- | ---: | ---: | ---: | ---: |
| Selective with script checks | 5.11% | 5.39% | 2.13% | 2.45% |
| Up to four characters | 3.02% | 3.24% | 2.04% | 2.38% |
| One total, direct or indexed | 2.99% | 3.23% | 2.04% | 2.39% |

The one-total version was below 5% in 18 of 19 families on each of
the first two tests. On the short natural sentences, 94.6% of counts
below 20 tokens landed within one token. Among the other counts,
87.7% landed within 5%. The largest relative miss in this latter
group was 25%. Ignoring repetitions in the four-character version
raised error on the stress inputs from 3.24% to 7.17%.

These earlier tests helped shape the approach. The separate evaluation
below uses previously unused inputs.

## Evaluation

The [validation sets](guard.md) include both the natural Chinese
sentences and the repeated separators that motivated this work.
We also retained the ten earlier workloads. Only after checking those
results did we evaluate the new texts.

* The command groups use test IDs from
  [MASSIVE](https://github.com/alexa/massive) left after removing
  the two previous draws of 512 IDs. We use the same source IDs
  for Chinese and Japanese before duplicate filtering.
* The conversation group uses Chinese turns in the
  [OpenAssistant file](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/main/data)
  from the earlier [short text study](pieces.md). We exclude entire
  conversation trees touched by that draw.
* The [C3](https://github.com/nlpdata/c3) group contains unused
  question fields. Associated passages and dialogues appeared in
  earlier validation, so these questions are a related test.

We kept inputs through 4,096 bytes and applied the earlier duplicate
and overlapping passage checks. The checks excluded 1,133 blank
or duplicate examples and four overlapping passages. The 7,185
remaining texts were pinned in `50db846`. Independent local tokenizer
implementations agreed with regular Tocolo on all 136,515 counts.
The comparison weights each of
19 tokenizer families equally in the mean weighted error. Paired
intervals resample source items with related fields together.
Measured time, speed ratios and operating-system estimates of CPU
energy use medians across o200k, Gemma 4, Llama 4 and Qwen 4 on
one Apple M5 Max. All timings use an initialized counter.

[Fit checks](../lab/phrase_parameters.json) · [Aggregate results](phrases.json) · [Reproduction](../lab/POLICY.md#check-savings-on-short-phrases)
