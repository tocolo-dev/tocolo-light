# Choosing a scoring method from the input

**Selective met both goals for all 19 tokenizer families on each
of the two new tests.** On everyday text it was 28.7× as fast
as regular Tocolo with 2.33% weighted error. On long Chinese
contexts it was 393× as fast with 2.40% error. The two goals are
at least 10× speed and at most 5% weighted error within one family.

[Try Selective in Rust](selective.md). It shares all of Balanced's
tables. It used 57% of Balanced's
time on everyday inputs and 48% on long Chinese contexts, at a cost
of 0.42 and 0.25 percentage points of extra error. For the lowest
latency on short text, Direct and Fast are cheaper. For more accurate
estimates, Balanced remains attractive. The more complex character
route did best on average. It also introduced an unusually large
miss on a question with repeated punctuation. See [the follow-up](guard.md).

## Time and CPU energy

The speed column compares each row to regular Tocolo. The last
column counts tokenizer families meeting both goals. The time units
change between the two tables. For more views, run
`python3 lab/scorecard.py --test everyday --relative balanced` or
`python3 lab/scorecard.py --test longform --all-methods`.

| Everyday inputs | ns per call | CPU J per million | Speed | On target |
| --- | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | ~0.67 | ~0.0047 | ~8,200× | 0/19 |
| Characters ÷ 4 | 25.2 | 0.190 | ~217× | 0/19 |
| Direct | 92.5 | 0.726 | 59.2× | 19/19 |
| Fast | 157.6 | 1.193 | 34.7× | 19/19 |
| Sparse corrections | 180.0 | 1.325 | 30.5× | 19/19 |
| **Selective** | **191.5** | **1.430** | **28.7×** | **19/19** |
| Routed Fast, grouped | 213.8 | 1.503 | 25.6× | 19/19 |
| Blocks | 257.7 | 1.855 | 21.2× | 19/19 |
| Routed Blocks | 320.1 | 2.213 | 17.1× | 19/19 |
| Balanced | 335.6 | 2.425 | 16.4× | 18/19 |
| Dense corrections | 359.0 | 2.601 | 15.2× | 18/19 |
| Routed Balanced, grouped | 363.2 | 2.573 | 15.1× | 17/19 |
| Regular Tocolo | 5,478 | 34.62 | 1× | — |
| Sampled Tocolo | 5,536 | 34.60 | ~1× | — |

Selective's slowest family still reached 17.0×. Balanced reached
9.64× for Gemma 4, the only family that missed its speed target.
Relative to a stored byte length, Selective used 286× the time and
303× the estimated CPU energy. Its advantage is how much error
it removes for roughly 191 extra nanoseconds per input. Sub-nanosecond
length timings include the cost of the benchmark loop.

| Long Chinese inputs | µs per call | CPU J per million | Speed | On target |
| --- | ---: | ---: | ---: | ---: |
| Characters ÷ 4 | 0.938 | 7.32 | ~810× | 0/19 |
| Direct | 0.761 | 5.92 | 1,002× | 13/19 |
| Fast | 0.867 | 6.24 | 881× | 12/19 |
| Sparse corrections | 1.069 | 7.51 | 715× | 18/19 |
| Routed Fast, grouped | 1.204 | 8.02 | 637× | 16/19 |
| **Selective** | **1.939** | **14.47** | **393×** | **19/19** |
| Blocks | 3.129 | 22.27 | 244× | 17/19 |
| Balanced | 4.026 | 28.82 | 187× | 19/19 |
| Dense corrections | 5.638 | 39.61 | 136× | 19/19 |
| Routed Balanced, grouped | 6.700 | 45.63 | 114× | 19/19 |
| Routed Blocks | 7.273 | 49.02 | 104× | 19/19 |
| Regular Tocolo | 762.3 | 4,842 | 1× | — |
| Sampled Tocolo | 762.9 | 4,863 | ~1× | — |

Rust already knows the byte length of a string. Counting Unicode
scalars requires a scan. On these long inputs Fast needed less time
and energy than counting scalars and dividing by four. Dividing a
stored byte length still took about 0.68 ns. An existing Python
string stores its character count. See [client results](clients.md)
for that different baseline.

The largest input was 79,203 bytes, below the
[default Tocolo sampling threshold](documents.md#when-regular-and-sampled-tocolo-diverge).
Sampled Tocolo returned identical counts to regular Tocolo on these
sets and cost about the same. All Light methods used one thread.
These are warm batch averages on borrowed Rust strings. See
[individual calls](latency.md) for a separate latency distribution.

### Does Selective work across the earlier workloads?

Against the earlier validation panels it cleared the 5% error target
on 19 families for seven of eight panels. The exception was the
Chinese and Japanese reading set, where three families missed it
and the worst family reached 5.77%. On the math, API and emoji mix,
Selective had 3.07% error, slightly worse than Fast at 2.98%.

We timed four representative families again on the earlier SQL and
science set. Selective needed 65.3 ns and met both targets on all
four, with a minimum speedup of 10.30×. Balanced took 88.0 ns and
missed the speed goal in all four. That speed difference makes
Selective worth testing for frequent, short requests.

## Error across requests

There were 13,169 everyday inputs and 309 separate long Chinese
contexts. Both groups have reference counts for 19 families.
Lower weighted error is better. The hit columns give the fraction
of individual estimates within 5% of the reference for texts with
at least 20 tokens. Higher is better there.

| Method | Everyday error | Everyday hit | Long Chinese error | Long Chinese hit |
| --- | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | 22.32% | 11.0% | 24.98% | 11.3% |
| Characters ÷ 4 | 34.22% | 8.5% | 60.96% | 0.0% |
| Direct | 3.32% | 70.0% | 3.62% | 68.8% |
| Through 128 | 3.23% | 72.7% | 3.62% | 68.8% |
| **Fast** | **2.64%** | **79.8%** | **3.94%** | **65.9%** |
| Sparse corrections | 2.51% | 80.2% | 3.16% | 77.6% |
| Routed Fast | 2.31% | 81.9% | 3.64% | 71.3% |
| Selective | 2.33% | 81.1% | 2.40% | 84.4% |
| Blocks | 2.15% | 83.7% | 2.92% | 75.8% |
| **Balanced** | **1.91%** | **85.6%** | **2.15%** | **87.6%** |
| Dense corrections | 1.83% | 85.6% | 2.14% | 88.0% |
| Routed Blocks | 1.90% | 85.4% | 1.98% | 90.9% |
| Routed Balanced | 1.665% | 87.0% | 1.98% | 90.9% |

Below 20 tokens, a one-token miss already exceeds 5%. In the 80,727
such everyday counts, Fast was within one token 86.5% of the time,
Balanced 89.9%, and Routed Balanced 92.1%. For bytes and characters
divided by four the rates were 36.2% and 30.5%.

### Why changing the divisor cannot solve this

Take every input with the same byte length. For one tokenizer, choose
the median true token count of those inputs. That minimizes the total
absolute error for this length. Repeat for every length and every
tokenizer. This [retrospective bound](../lab/length_bound.py) gets
to see all the answers, including the answer to every unique length.

| Information available on the everyday inputs | Divide by four | Best possible in hindsight |
| --- | ---: | ---: |
| UTF-8 byte length | 22.32% | 7.65% |
| Unicode scalar count | 34.22% | 18.03% |
| Both lengths | — | 2.43% |

Even a separate lookup table for every length and family cannot
reach 5% on this test using either length by itself. Balanced beat
the lower bound for the two lengths together. The original
[two-string example](preview.md#two-strings-with-the-same-length)
shows the same problem on a small scale. This is a result about
these inputs. All 309 long contexts have unique byte lengths, so
their perfect hindsight score says nothing about new examples.

## Where routing helps and hurts

The selector sent 2,180 everyday inputs to the character path in
both modes. On long contexts, it selected 255 inputs in Fast and
253 in Balanced. The detailed route lowered average error against
Balanced for every family in both tests. The change was −0.248
percentage points on everyday inputs with a paired 95% interval
of −0.281 to −0.215. On the long contexts the corresponding change
was −0.166 points, with an interval of −0.243 to −0.087.

| Source | Inputs | Fast | Routed Fast | Balanced | Routed Balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat messages and conversations | 3,116 | 2.86% | 2.62% | 1.81% | 1.67% |
| Programming | 2,043 | 2.10% | 2.07% | 1.59% | 1.57% |
| SQL | 3,027 | 4.20% | 4.20% | 3.92% | 3.92% |
| Translated sentences | 2,984 | 4.30% | 4.22% | 3.54% | 3.48% |
| Traditional Chinese reading | 1,999 | 1.87% | 1.05% | 1.72% | 1.00% |
| Long conversations | 59 | 5.43% | 4.43% | 2.36% | 2.17% |
| Long news | 85 | 5.68% | 3.35% | 3.41% | 2.71% |
| Long stories | 116 | 3.62% | 4.49% | 2.01% | 1.91% |
| Long tables | 49 | 2.16% | 2.25% | 1.37% | 1.55% |

The two Fast changes pull in different directions on long texts.
Sparse corrections alone lowered error from 3.94% to 3.16%. Adding
character routing raised that to 3.64%. For long stories the
corresponding figures were 3.62%, 2.98% and 4.49%. The extra
information from distributed samples mattered more there.

### Risk near a limit

In the 169,484 everyday counts with at least 20 reference tokens,
the 95th percentile absolute percentage error was 10.0% for Fast,
8.89% for Balanced and 8.57% for Routed Balanced. The largest errors
were 65%, 55% and 130%. The routing change reduced misses above 10%
from 4,713 to 4,117, but raised the count above 50% from two to 16.
The [repeat check](guard.md) treats these as validation observations.

The table counts how often an allowance still fell short of the
reference. The allowance multiplies the estimate by one plus the
margin and rounds up. Rounding matters for small counts.

| Method | Add 5% | Add 10% | Add 20% |
| --- | ---: | ---: | ---: |
| Bytes ÷ 4 | 55,697 | 48,880 | 36,686 |
| Characters ÷ 4 | 79,256 | 73,944 | 64,307 |
| Fast | 6,536 | 1,613 | 106 |
| Blocks | 5,656 | 1,384 | 55 |
| Balanced | 6,062 | 1,453 | 63 |
| Routed Balanced | 5,130 | 1,207 | 50 |

A user who needs a guaranteed fit must count the complete request
exactly. A favorable weighted error alone gives no such guarantee.

## Decisions in the Rust path

These are private comparisons using the existing scoring tables.
The [routing code](../lab/policy.rs) sees only the string and the
resolved family. The thresholds were chosen on prior validation sets.

| Choice | Ordinary text | Predominantly Han text |
| --- | --- | --- |
| Through 128 | Blocks through 128 bytes, then Direct with 4 KiB | Same rule |
| Selective | Balanced through 128 bytes, full Fast to 4 KiB, then a quarter of the corrections | Same rule |
| Routed Fast | Fast through 2 KiB, then two corrections in half the sampled windows | 2 KiB character and pair estimate |
| Routed Blocks | Blocks from 129 to 8,191 bytes, otherwise the denser calculation | Same as Routed Balanced |
| Routed Balanced | Denser calculation at all lengths | Character and pair estimate through 4 KiB, then combine with Balanced |

* **Sparse corrections** keep the Fast scan on short text. On longer
  text they spend the same 2,048 interior lookups as Fast, split
  between first-pass scores and a smaller number of detailed
  corrections. The cap is still 2 KiB.
* **Dense corrections** use the full Balanced score at every selected
  pair. They cover the interior through 8 KiB, then sample in 16-byte
  windows. At 128 KiB of input the budget rises to 16 KiB. Each
  method keeps the true endpoints, neighbor bytes and run checks.
  These are additional to the interior budget. See [sampling](multirate.md).
* **Selective** keeps the 21 MiB Balanced tables and length-dependent
  sample budget. Above 4 KiB it reads the three-byte score throughout
  the sample, then applies both corrections in one out of four
  32-byte windows. That halves the lookup count on sampled interiors
  relative to Balanced at the same budget. The scored endpoints and
  very short tails can cause small deviations in total work.
* **Chinese routing** uses the [same selector](han.md) as the reading
  study. The ordinary estimate stays available if the sample fails
  the script checks. The two Balanced variants on long selected texts
  use the smaller of ordinary Balanced and the average of ordinary
  Balanced and the 4 KiB character estimate. The average rounds ties
  to even. On the earlier long transcripts the character estimate
  tended to run high. Ordinary Balanced had also overcounted some
  earlier question-answering contexts. This one-sided rule can
  increase the risk of underestimation.
* **The cost of combining options** includes carrying more tables.
  Candidate Fast uses 17 MiB and Balanced adds 4 MiB per family.
  The sparse path needs that second table too. The shared block
  correction needs another 4 MiB, the character route just over
  2 MiB. Direct has a separate 16 MiB table. The comparison worker
  loads every control.

### Checking a faster implementation of the same calculation

The [alternate character loop](../lab/han_scan.rs) precomputes a
weighted contribution and a pair index for each code point in the
basic multilingual plane. A 512 KiB buffer per family is prepared
before timing. Characters outside that plane have a common fallback.
The first variant uses Rust character iteration. The second handles
four adjacent three-byte characters together when the lead bytes
permit it. Both versions retain the pair discounts and integer
rounding. They check the selected route as well as the final count
against the original implementation. No tables are built during
an estimate. On long Chinese text, grouping reduced Routed Fast
from 1.568 to 1.204 µs per call and Routed Balanced from 7.255 to
6.700 µs. The original versions remain in the aggregate report.

## What was held out

We saved the new [input manifest](../lab/policy_inputs.json) in
`8f22b18` and the routing choices in `c7cb9db`. The duplicate and passage checks removed 1,015 blank
or repeated strings and 279 overlapping passages. Inputs used by
earlier studies served only for validation. No new parameter file
was fitted for the routing comparison.

* **Everyday** has 13,169 texts and 8,158,277 UTF-8 bytes. Unused
  rows of [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
  contribute requests, responses and serialized conversations.
  The other sources include [XNLI](https://huggingface.co/datasets/facebook/xnli)
  translations, the [programming and SQL corpora](field.md) and
  passages and questions in traditional Chinese from
  [DRCD](https://github.com/DRCKnowledgeTeam/DRCD).
* **Longform** is deliberately concentrated on Chinese long contexts.
  The 309 [CLongEval](https://huggingface.co/datasets/zexuanqiu22/CLongEval)
  inputs contain 9,780,059 bytes of stories, news, conversations and
  tables. [Intact LongBench contexts](documents.md) are a separate,
  broader validation set.

A second tokenizer path agreed with regular Tocolo on all 256,082
raw-text reference counts. These checks cover 19 distinct local
tokenizers. Model aliases sharing the same tokenizer do not add
observations. Wire format, tools, attachment tokens and service
overhead are outside this experiment.

We rebuilt each of the 19 [private preview archives](preview.md)
as a dependency of a separate Rust program. Fast and Balanced
matched these frozen controls on all 256,082 pairs per mode. The
[archive check](archive-check.json) includes each package hash.
The switch, routing and table experiments remain separate from
those archives.

Within each family, weighted error divides the sum of absolute token
misses by actual tokens. We average the 19 percentages equally.
Individual hit rates pool the qualified input and family pairs. The
95% intervals use 2,000 paired bootstrap samples, resampling source
items within each source. All translations or fields from an item
stay together. The intervals describe variation within these groups.

The [CPU meter](energy.md) rotates five trials in each of three new
processes per family on an Apple M5 Max. Ready Rust counters borrow
UTF-8 strings. Time, estimated process CPU energy and speed ratios
are separate medians. We compute each ratio within one family first.
One microjoule per call equals one CPU joule per million calls.
Language conversions and process startup have separate [costs](clients.md).

[Aggregate results](policies.json) · [Reproduction](../lab/POLICY.md)
