# Estimating an edited prompt

An estimate can be close to the total and still make a live counter
look broken. In the [phrase study](lexicon.md), one extra letter
made the estimate jump by as much as 83 tokens relative to the true
change. At 4,097 bytes the whole input had switched to another
scorer. At other lengths the samples themselves moved.

For an application that can hold state and only appends text, start
with the [streaming API](stream.md). Here we study a different case.
Every call gets a whole string. The implementation holds no previous
result and knows nothing about the edit position.
If the caller knows that position, the [edit experiment](steady.md)
can reuse an initial scan.

## What happened on the reserved edits?

**Holding samples at the same positions helped when appending.**
It did much less for an insertion earlier in the text. At 131,071
bytes, appending a character to one excerpt left the exact Mistral
count at 43,005. Balanced dropped by 1,811. On the same length
test the largest error in the change was two tokens with either
large grid below. Only ten source documents reached that length.

We used 1,944 groups from 1,318 distinct source rows. Each position
has 36,936 comparisons with an independent tokenizer, one per group
and family. The input lengths deliberately emphasize the limits.
These frequencies do not represent traffic in an application.

| Method | Mean error on append | Largest on append | Mean at front | Mean in middle |
| --- | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | 0.52 | 3 | 0.44 | 0.83 |
| Characters ÷ 4 | 0.60 | 3 | 0.63 | 1.04 |
| Fast | 9.84 | 540 | 29.74 | 21.68 |
| Selective | 14.78 | 1,285 | 29.36 | 24.37 |
| Balanced | 11.14 | 1,811 | 19.69 | 16.23 |
| Four | 0.41 | 6 | 15.29 | 11.27 |
| Full | 0.40 | 6 | 15.21 | 11.06 |
| Fade at 4 KiB | 0.34 | 6 | 14.50 | 10.70 |
| Prefix at 4 KiB | 0.33 | 7 | 13.45 | 9.90 |

The length rules had small changes but large errors in the total.
Across the 11,664 versions, weighted error was 19.41% for bytes
and 37.71% for characters. Four had 2.90% and Full had 2.30%.
The [two-alignment experiment](steady.md) checks whether scoring
both possible positions of each pair can stabilize all three edits.

The largest jumps persisted **between** the cutoffs. In 695 groups
drawn from nine intermediate length ranges, Balanced missed the
change by up to 230 tokens and Selective by 410 on append. Four
missed by at most six and exceeded five on only one of 13,205
comparisons. Across all appends the paired 95% interval for the
reduction in mean error from Selective to Four was 12.20 to 16.69
tokens. The change in total accuracy can go the other way.

### Crossing the phrase limits on real excerpts

At 512 bytes the largest error in the change dropped from 18
with the capped phrase route to two with Prefix. At 4,096 bytes
it dropped from 157 with the hard switch to two with Prefix.
Each comparison covers 96 groups and all 19 families. Elsewhere
the 512-byte prefix could miss by 12. The 4 KiB prefix missed by
up to seven. Eligibility and the first cut position can still change
when a different character is inserted earlier.

One remaining risk is a decrease when the true count holds or
rises. There were 2,611 such appends with Four, 5,939 with Balanced
and 8,098 with Selective. A stable estimate can still move by one
token in the wrong direction. Enforcing a strict context limit
requires an exact count.

## Error in the whole estimate

These are earlier validation inputs. In each cell we take the
total absolute error divided by the total true count within each
family, then average the percentages across 19 families.

| Inputs | Selective | Balanced | Small grid | Four | Full | Prefix 4 KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Everyday | 2.33% | 1.91% | 2.47% | 2.31% | 1.89% | 1.93% |
| Code, SQL and translations | 2.84% | 2.62% | 2.82% | 2.77% | 2.61% | 2.44% |
| Math, API text and emoji | 3.07% | 2.87% | 2.81% | 2.81% | 2.84% | 2.81% |
| Intact documents | 2.65% | 2.52% | 3.73% | 2.99% | 2.35% | 2.82% |
| Long Chinese | 2.40% | 2.15% | 3.72% | 3.20% | 2.16% | 2.85% |
| Chinese with separators | 8.09% | 6.65% | 6.81% | 6.81% | 6.65% | 1.89% |

The new Full grid was a little more accurate than Balanced on
intact documents. It can read more bytes. A single document still
missed by 26.9% and the largest absolute undercount was 5,293 tokens.
The prefix rule retains the phrase benefit on short commands and
repeated separators but lost accuracy against Selective on both
long workloads.

## How much does stability cost?

On everyday inputs Four took **220 ns per call** compared with
191 ns for Selective. On intact documents, Four took 2.67 µs
and Selective took 1.82 µs. Selective also had lower error on
those documents. Four is most useful when appends need to look
consistent and an application cannot retain a session.

Every cell gives **nanoseconds per call** followed by **CPU joules
per million calls**. Both columns of each pair are better when
smaller. Each method takes the complete, already assembled input.

| Method | Everyday | Code, SQL and translations | Math, API and emoji |
| --- | ---: | ---: | ---: |
| Selective | 191 / 1.43 | 77.8 / 0.57 | 88.1 / 0.68 |
| Balanced | 334 / 2.42 | 114 / 0.82 | 160 / 1.17 |
| Four | 220 / 1.64 | 89.0 / 0.65 | 109 / 0.81 |
| Half | 258 / 1.91 | 98.4 / 0.71 | 129 / 0.96 |
| Full | 351 / 2.56 | 115 / 0.83 | 162 / 1.19 |
| Prefix 4 KiB | 287 / 2.13 | 109 / 0.79 | 111 / 0.85 |
| Regular Tocolo | 5,335 / 33.20 | 1,167 / 7.24 | 1,652 / 10.16 |

For the long texts below the time unit changes to **microseconds
per call**. The second number still gives CPU joules per million.
The speed columns compare each method to regular Tocolo.

| Method | Intact documents | Speed | Long Chinese | Speed |
| --- | ---: | ---: | ---: | ---: |
| Selective | 1.82 / 13.11 | 196× | 1.96 / 14.21 | 379× |
| Balanced | 3.62 / 25.16 | 99× | 4.06 / 28.14 | 184× |
| Four | 2.67 / 20.18 | 134× | 3.08 / 23.04 | 242× |
| Half | 3.26 / 23.60 | 110× | 3.57 / 26.15 | 209× |
| Full | 4.99 / 35.58 | 72× | 5.67 / 40.30 | 132× |
| Prefix 4 KiB | 4.68 / 32.82 | 76× | 7.94 / 56.08 | 93× |
| Regular Tocolo | 357 / 2,528 | 1× | 747 / 4,507 | 1× |

Selective, Four and Half each reached both 10× speed and at
most 5% weighted error in all 20 timed combinations of input set
and family. Full reached both in 15 of 20. Checking the first
4 KiB for phrases can be expensive. Prefix took roughly four
times as long as Selective on the long Chinese test.

We timed four families, o200k, Gemma 4, Llama 4 and Qwen 4, on
one Apple M5 Max. The accuracy table above uses all 19. Each Rust
process took the median of five warm rounds targeting 100 ms per
method. We used the median across three processes per family and
then across families, pairing ratios within a family. The last
Llama 4 process ran unusually slowly on several document methods.
The median includes all three processes. The [energy measure](energy.md)
covers the benchmark process on macOS. All counters were ready,
running on one thread with borrowed strings.

## What counts as a good update?

If a counter goes from 80 to 83 when the exact tokenizer goes from
82 to 83, the error in the update is two tokens. We use the absolute
difference between the estimated change and the true change. Token
merges can make the exact count go down. We call a decrease false
only when the estimate goes down and the reference stays level or
rises. We report errors in the total separately.

## Keep the same locations as text grows

[Selective](selective.md) usually spreads its samples across the
entire string. A small change in length can shift many of them.
The [experiment](../lab/grid.rs) anchors 32-byte blocks to the
beginning of the string. Each block holds 16 positions, two bytes
apart. Each score has its real neighboring bytes, including across
a block boundary. The true ends get the full six-byte calculation.

Imagine eight consecutive blocks. For each adjoining pair, a hash of
the pair index picks one to keep. As the input grows, the weight on
one rises gradually from one to two while the other falls from one
to zero. At the next level there are four contributing blocks, one
from each original pair. Repeat the process on neighboring survivors.
This keeps a picked block at the same absolute position. It also
avoids always picking the same side of a pair in periodic text.

The stored weights use 16 fractional bits. We divide by the weight
of the actual positions visited, accounting for a partial last block.
A shared 36 KiB table holds the block choices for the first nine
levels. Beyond that the scorer follows the same hash rule directly.

* **Small grid** starts reducing coverage after 2 KiB of interior
  pairs and visits at most 4 KiB of them. It uses the four-byte price.
* **Large grid** starts reducing coverage after 4 KiB. It holds the
  sampling fraction constant from 16 to 32 KiB and again from 64 to
  128 KiB. Its final target is 16 KiB. During the gradual change it
  may visit up to 32 KiB. These bounds exclude the ends, neighboring
  bytes, repeated-run checks and any separate phrase work.
* **Four** applies the three-byte lookup and its four-byte correction.
  **Full** adds the six-byte correction. **Half** and **Quarter**
  apply the three-byte score everywhere they visit and multiply
  both corrections by two or four on a fixed subset of the original
  blocks. They choose one detailed block per group before sampling.
  Every visited block in the first 128 bytes gets full detail. None
  of these methods learns new parameters.

## Leave the phrase scorer gradually

On eligible Japanese, Chinese and Korean text we test two ways of
using the [phrase rule](lexicon.md#what-happens-at-a-repeated-separator)
through 512 or 4,096 bytes. In both cases ordinary text uses the
large four-byte grid. A separate comparison uses the quarter rule.

* **Fade** blends the two whole-input estimates during the last
  quarter of the allowed length. At the limit the ordinary estimate
  gets the entire weight. This costs a second calculation on eligible
  inputs in the transition interval.
* **Prefix** retains the phrase cost up to the last complete character
  at or below the limit and estimates the suffix separately. The
  starting charge is paid once. If the prefix is ineligible, the
  ordinary scorer handles the whole input. Cross-boundary merges
  can still be missed, and the prefix can cost up to 4 KiB of extra
  work on every call.

### Revisit the constructed lists

For each tested length we generated 144 lists and checked the
crossing on all 19 tokenizers. These examples guided the design.
The numbers below are errors in the change, in tokens.

| Limit | Rule | Mean | Largest | Over five |
| --- | --- | ---: | ---: | ---: |
| 512 B | Hard switch from phrases | 3.75 | 16 | 650 |
| 512 B | Fade | 0.31 | 2 | 0 |
| 512 B | Prefix | 0.80 | 1 | 0 |
| 4 KiB | Hard switch from phrases | 15.85 | 83 | 2,055 |
| 4 KiB | Selective | 10.16 | 33 | 1,773 |
| 4 KiB | Four or Fade | 0.32 | 2 | 0 |
| 4 KiB | Prefix | 0.79 | 1 | 0 |

The prefix version had the best worst case in this test. It often
charged one token for a new single-letter suffix even when that
letter would merge into the preceding text. The fade gave a smaller
mean error in the change. Just above 4 KiB the prefix method also
kept the total closer on these lists, at 0.38% weighted error
compared with 1.89% for the four-byte grid.

## How the comparison works

The [generator](../lab/grid_inputs.py) selects excerpts from the
earlier everyday, technical, long document and long Chinese groups.
It draws up to 24 qualifying rows per group at each of 17 cutoffs
and within nine ranges between them. The exact thresholds include
the scorer limits and byte offsets where interior sampling changes.
A source must contain enough bytes for the entire excerpt and two
extra characters. The generator adjusts the start and end to valid
UTF-8 boundaries. These excerpts come from earlier evaluation
material. Some rows contribute to multiple lengths.

Each group has six texts. One is the prefix just before crossing.
Three variants add the next Unicode scalar at the end, at the front
or in the middle. Two more check the surrounding steps by removing
the previous character or appending the next two to the prefix.
All comparisons use reference changes at the same position. The
paired intervals resample source rows 2,000 times, keeping a row's
lengths and 19 tokenizers together.

The [independent check](../lab/grid_audit.py) prices all interior
positions and drops blocks level by level. The Rust scorer starts at
the final level and looks up each surviving position. The report
checks counts against the earlier full scorer for tiny inputs and
run shortcuts. For the prefix rule it also checks the two parts
separately. No source text, model artifacts or individual outputs
are distributed with these results.

[Aggregate results](grid.json) · [Reproduction](../lab/POLICY.md#check-edits-at-sampling-boundaries)
