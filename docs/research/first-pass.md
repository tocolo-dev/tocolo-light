# What does a first count cost?

> **Status update.** The L2-resident 4-byte architecture, single-buffer grouped
> reads, compact short-text lookup, and O(1) `Stream::resume` /
> `Fragment::averaged_tokens` discovered in this study have been consolidated
> into the stable unified all-26 (+ `Universal`) [`v3` engine](v3.md). The
> temporary `experimental` feature and separate external-pack modules
> (`Pair128`, `Compact`, `Segmented`, `Specialized`, `Editable`) have been
> retired; the historical measurements below are preserved for provenance.

For long agent requests, see the [later grouped reads and accuracy
study](agent-first-pass.md). It revisits the earlier timing result
below with balanced launch order and separate tests of individual calls.

**Use Pair128 to preview many longer texts. Keep full Tocolo for the
final count.** On 768 replies and forum posts for GPT-5.5 the 128 KiB
prototype took **213 ns per string** with 3.35% weighted absolute error.
The older 36 MiB estimator took 962 ns with 1.63% error. Exact counting
took 5,659 ns. The [same comparison on short questions](#where-the-small-scorer-makes-mistakes)
shows why a single fast heuristic is hard to recommend for every input.

These are local Rust measurements on an Apple M5 Max. A first pass means
the first trip through a set of previously uncounted strings with a newly
constructed counter. It includes the cost of warming the lookup tables
across that set. [Starting a counter](#starting-a-counter) and
[coming back to a single call](#one-call-between-other-jobs) have different
costs. All figures concern raw UTF-8 text. They exclude message framing,
tools, media and any cross-language conversion.

| What the application needs | Where to start |
|---|---|
| One final prompt, a hard budget or short questions | Full Tocolo with a supported exact tokenizer. See [errors on short text](#where-the-small-scorer-makes-mistakes). |
| A quick estimate of many strings over 512 bytes | [Pair128](#first-pass-on-the-seventh-draw), with one pack per active family. |
| New tool output after an unchanged history | [Resume a checkpoint](agent-counting.md) and count the additional text. |
| A new or edited agent history | See [complete requests](agent-counting.md#what-does-one-long-request-cost-in-rust) and [one call after unrelated reads](agent-counting.md#what-if-the-caller-only-has-one-request). |
| Just one call after doing other work | Check the [cost after memory traffic](#a-single-call-after-unrelated-work) with the counter already loaded. |
| One count in a new process | Compare [setup plus the count](#loading-the-table-for-just-one-request). |
| Exact results for a subset of a large collection | [Filter and verify](#what-if-the-application-still-needs-exact-answers) only when some valid items can be discarded. |

The size of the pack refers to **one active tokenizer family**.
Pair128 uses two 64 KiB tables and no word dictionary. A four-byte
context supplies both addresses. Look up a base score for the first
two bytes and a signed correction for all four. Sum the scores for
overlapping contexts two bytes apart and round once. On long inputs,
sample blocks spread through the text. The [Rust example](#trying-the-scorer-in-rust)
uses a local pack. The [size comparison](#how-much-of-the-table-is-active)
shows how much of the data the loop actually touched.

## Was 36 MiB hurting us?

Yes. The experiment points to **where the code reads** as the important part.
A trace of the old estimator on 1,152 mixed development inputs found
46,675 distinct 128-byte lines, about 5.7 MiB. The correction table alone
accounted for 41,018 lines scattered across all 1,024 of its 16 KiB pages.
English intent queries touched just 658 KiB of lines across all three tables.
The [trace](../lab/cache/results/footprint.csv) measures distinct addresses.
We did not observe hardware misses directly.

To separate the cost of memory access from changes in the learned scores,
I replicated each correction across adjacent slots and used extra hash bits
to select a copy. The [same compiled loop](../lab/cache/spread.rs) returned
the **same count for every input**. Each run read an unrelated 64 MiB first.
Here are the medians of four tokenizer medians for the mixed development
set, in ns per string.

| Correction table span | 1 MiB | 2 MiB | 4 MiB | 8 MiB | 16 MiB | 32 MiB | 32 MiB allocated, 1 MiB addressed |
|---|---:|---:|---:|---:|---:|---:|---:|
| First pass | 302 | 366 | 489 | 701 | 888 | 971 | 302 |

Spreading identical scores across 32 MiB cost **3.2×**. Allocating and
initializing the same space while reading only the first MiB during scoring
cost almost nothing extra during the pass. On the English intent queries,
the corresponding change was only about 54 to 57 ns. The test used an
earlier version of the short-word table. Use it for [layout comparisons](../lab/cache/results/spread.csv)
within that test, separately from the production-shaped measurements below.

The machine reports a 128 KiB L1 data cache on its performance cores and
16 MiB L2 per six such cores. Compact's **2.0625 MiB plus eight bytes**
is small enough for that shared L2 under favorable conditions. Only
1.0625 MiB is used for ordinary inputs over 128 bytes. Other threads, inputs
and simultaneous profiles compete for space. We did not pin cores or read
hardware cache or translation counters, so we cannot attribute the change
to a particular cache level or separate cache misses from address translation.

## What changed in Rust?

[Compact](../src/v3/compact.rs) predicts the number of token starts at two
adjacent byte positions. It reads a 64 KiB table keyed by two neighboring
bytes, then adds a signed correction from a 1 MiB table keyed by five bytes
of context. The two indices are independent. Both scores are integers.
The original [Segmented](../src/v3/segmented.rs) used two 16 MiB tables.

Short strings are harder because one token can dominate the error. Through
128 bytes, both estimators look up space-delimited segments first. Compact
packs three fingerprints and counts in a single eight-byte bucket and uses
1 MiB total for this step. For an unknown segment it averages the two
possible alignments of the byte scorer. Longer texts use one alignment
with a bounded sample of up to 4, 8 or 16 KiB depending on length. Both
counters keep the existing run checks, sampling locations and rounding.

This is an offline fit to the eight training splits. No tokenizer vocabulary,
allocation, locks or model calls are required during counting. Each family
needs its own borrowed coefficient pack. The [Rust example](../examples/compact.rs)
and [replay guide](../lab/cache/README.md) explain how to use a local pack.
The experiment ships no weights and changes no default or binding.

## First pass on new text

The [selection](../lab/cache/fresh.json) and [test plan](../lab/cache/PROTOCOL.md)
preceded scoring. All 154,090 full Tocolo counts agreed with the reference
pipelines on 8,110 texts across 19 profiles. We timed four of those profiles
on each workload, with seven rotations of method order. Each method ran
in a fresh process, with input parsing and construction timed separately
from counting. The ratios compare median sweep times within each matched
pair. Every timed worker's counts were checked.

**How to read the table.** A speed of 15× means exact counting took 15 times
as long. A pass requires at least 10× and at most 5% weighted absolute error
on the same workload and tokenizer. The two final columns count how many of
the four timed profiles passed both tests.

| Workload | Texts | Mean bytes | Compact speed vs exact | Segmented passed | Compact passed |
|---|---:|---:|---:|---:|---:|
| Commands in 24 languages | 4,608 | 58 | 14.44–21.71× | 4/4 | **4/4** |
| English intent queries | 928 | 40 | 3.86–5.54× | 0/4 | **0/4** |
| Short prompts | 738 | 67 | 7.20–9.49× | 0/4 | **0/4** |
| Chat, forum and SQL | 1,139 | 956 | 14.70–18.49× | 0/4 | **4/4** |
| Medium prompts | 576 | 241 | 29.01–35.62× | 3/4 | **4/4** |
| Rust files | 61 | 7,801 | 30.28–35.01× | 1/4 | **4/4** |
| Long contexts | 60 | 27,130 | 54.10–69.50× | 4/4 | **4/4** |

The first four workloads were primary. Compact passed **8 of 16** versus
Segmented's **4 of 16** on this same draw. The [earlier 2 of 16](release-assessment.md)
came from different texts. With the three diagnostic workloads included,
the scores are 20 of 28 and 12 of 28. Every passing Compact comparison
cleared the speed threshold in all seven rotations. The four profiles
were o200k (GPT-5.5), Gemma 4, Llama 4 Scout and Qwen 4.

[Matched comparisons](../lab/cache/results/paired.csv) ·
[All methods, rotations and CPU costs](../lab/cache/results/timings.csv)

### What does a nanosecond buy?

All rows use **the same GPT-5.5 mixed inputs**. The first pass excludes setup.
A repeated pass reuses the strings and the same counter. Both divisions
round up. Byte length is already stored in a Rust `&str`. Counting Unicode
scalar values requires reading the input.

| Method | First pass | Repeated | First-pass process energy | Error |
|---|---:|---:|---:|---:|
| Full Tocolo | 3,659 ns | 3,030 ns | 20.22 µJ | 0% |
| Full Tocolo sampled, defaults | 3,871 ns | 3,042 ns | 20.44 µJ | 0% |
| Light v3 Selective | 1,365 ns | 528 ns | 6.49 µJ | 2.06% |
| Segmented | 715 ns | 263 ns | 3.01 µJ | 1.78% |
| **Compact** | **232 ns** | **177 ns** | **1.82 µJ** | **2.64%** |
| Scalars ÷ 4 | 44 ns | 29 ns | 0.34 µJ | 23.43% |
| Bytes ÷ 4 | 0.99 ns | 0.65 ns | near measurement floor | 23.53% |

Default sampled counting fell back to exact counting on all 154,090
comparisons in this draw. The small differences in its time and energy
include that decision and run-to-run variability. These results say little
about larger inputs on which it actually samples.

If a million such first-pass exact counts can be replaced, the difference
amounts to **3.43 seconds of serial work and about 18.4 joules**. The
time and energy measurements cover the counter process including all
its threads. The energy figure uses the macOS process estimate. It includes
the request and reply to the timing harness, roughly 0.007–0.010 µJ per
string in the empty control here. The elapsed timer runs inside Rust around
the counting loop. Neither measure includes reading the pack. Hardware,
power state, layout and surrounding work can all change the result.

### One call between other jobs

A worker that serves one message at a time may lose most table locality
between requests. For a fixed subset of 192 mixed inputs, we read an
unrelated buffer before **each** timed call or batch. We used the median of
four rotations per batch and averaged per-string costs. The buffer read
itself is outside the timer. The following times use GPT-5.5, while the last
column spans all four timed profiles.

| Calls together | Intervening read | Exact | Segmented | Compact | Compact speed vs exact |
|---|---:|---:|---:|---:|---:|
| 1 | None | 3,695 ns | 665 ns | 269 ns | 12.44–15.62× |
| 1 | 8 MiB | 3,930 ns | 780 ns | 381 ns | 8.54–10.70× |
| 1 | 32 MiB | 7,176 ns | 1,471 ns | 1,069 ns | 6.71–9.09× |
| 8 | 32 MiB | 5,793 ns | 1,009 ns | 663 ns | 8.69–10.29× |
| 64 | 32 MiB | 4,152 ns | 794 ns | 382 ns | 10.59–12.92× |

This [stress test](../lab/cache/results/bursts.csv) includes clock overhead,
about 14–18 ns for one bytes ÷ 4 call on mixed text. Very short calls are
noisy. Even without added pressure a single GPT-5.5 intent saved only
about 77 ns. The pressure test also affects the input and the full counter.
The comparison leaves the actual state of each cache level unknown.

### Starting a counter

The first count in a process can be dominated by **loading the counter**.
In [20 fresh processes per combination](../lab/cache/results/launch.csv),
median setup plus one GPT-5.5 mixed count took 7,962 µs for full Tocolo,
2,963 µs for Segmented and 184 µs for Compact reading its file.
Embedding Compact with `include_bytes!` took 47 µs in total. That shifts
some cost into the first access, which alone took 45 µs for the embedded
version and 1.9 µs with the file already read. Launch and input parsing
are excluded, and the OS may already have cached file pages.

When full Tocolo **is already loaded**, paying only Compact's additional
file setup cost takes roughly 68 mixed estimates, 3,687 English intent
estimates or three long estimates to recover at the observed sustained
rates. This divides setup by the per-call savings and assumes those
estimates actually replace exact work. Checking every estimate exactly
afterward adds work.

### Accuracy across families

Weighted absolute percentage error (WAPE) is the sum of absolute count
errors divided by all true tokens. It gives more influence to longer
texts. These figures pool the 19 tokenizer profiles. Intervals come from
4,000 draws of source records, keeping profiles and translations together.

| Workload | Compact WAPE (95% interval) | Segmented | Bytes ÷ 4 | Scalars ÷ 4 | Compact 95th percentile miss |
|---|---:|---:|---:|---:|---:|
| Commands | 2.76% (2.65–2.88) | 2.17% | 29.95% | 40.45% | 2 tokens |
| English intents | 1.35% (1.14–1.56) | 1.16% | 18.50% | 18.50% | 1 |
| Short prompts | 3.52% (3.31–3.74) | 2.73% | 15.65% | 15.48% | 2 |
| Mixed | 2.56% (2.33–2.79) | 1.80% | 21.53% | 21.43% | 27 |
| Medium prompts | 4.21% (3.99–4.45) | 3.35% | 16.61% | 15.21% | 7 |
| Rust | 3.68% (2.11–5.31) | 1.51% | 22.06% | 22.06% | 220 |
| Long contexts | 3.08% (2.32–3.97) | 2.33% | 20.39% | 20.28% | 630 |

Compact cleared 5% in **133 of 133** workload and profile combinations.
The worst was 4.79% on medium prompts for Command A+. That is a useful
screening result. It does **not** make a ±5% margin safe for a prompt.

* On medium prompts, 4,033 of 10,944 estimates (37%) missed by over 5%.
  On short prompts, about 91% fell within one token.
* Pooling languages can hide real losses. Compact's command error reached
  8.63% in Chinese, 5.88% in Japanese and 5.70% in Russian. Segmented
  scored 4.52%, 4.15% and 5.80% respectively.
* The Rust interval crosses 5%. The largest underestimate was 24,161
  against 27,461 exact for a single cl100k source file. Reading **all**
  its bytes with the same scorer gave 24,105. Segmented gave 27,687.
  Across that Rust workload, disabling sampling moved WAPE from 3.68%
  to 3.67%. A larger sample alone will not solve that error. On long
  contexts, full coverage helped more, reducing WAPE from 3.08% to 2.72%.

The intervals describe the selected workloads. They do not account for
unseen languages or domains, or for similarities between files from the
same project. Kimi uses the earlier lab's piece boundary adapter, so
agreement with its reference does not validate that convention independently.

[All profiles](../lab/cache/results/profiles.csv) ·
[Aggregate accuracy](../lab/cache/results/accuracy.csv) ·
[Sources and languages](../lab/cache/results/sources.csv) ·
[Intervals](../lab/cache/results/intervals.json) ·
[Worst misses](../lab/cache/results/extremes.csv) ·
[Full coverage](../lab/cache/results/coverage.csv)

## Can we do better with fewer reads?

Three ideas survived development screening. The first reused one
eight-byte load for two overlapping contexts. The other two switched to
a **128 KiB scorer above 512 bytes**, preserving Compact on smaller inputs.
One used two lookups per pair. The other combined two adjacent pair scores
and a single correction per quartet. The smaller tables performed poorly
on 129–512 byte development strings, which set the threshold.
See the [fit sizes](../lab/cache/results/size.csv),
[loop study](../lab/cache/results/engine.csv) and
[errors by length](../lab/cache/results/lengths.csv).

We froze the [sixth draw](../lab/cache/transfer.json) and
[criteria](../lab/cache/FOLLOWUP.md) before scoring. All 59,489 exact
counts agreed with the reference pipelines. Shared loads preserved all
486,799 counts across development and both draws. A separate implementation
also reproduced integer scoring at the individual sampling positions for
1,688 ordinary inputs over 128 bytes in the sixth draw, including 374
sampled inputs.

Here a saving of 20% means an estimator used 80% of Compact's time.
For each measure, take the median of 12 within-profile ratios across
mixed, code and dialogue workloads. The pressure column measures a
complete pass after reading an unrelated 64 MiB. All accuracy tests
include the shorter chat workload as well.

| Change versus Compact | First-pass time saved | Pressure time saved | Repeated time saved | First-pass energy saved | Error ≤5% | Decision |
|---|---:|---:|---:|---:|---:|---|
| Shared loads | 2.6% | 3.3% | 3.7% | 5.7% | 76/76 | Below the 5% speed threshold |
| **Two-byte scorer** | **22.8%** | **34.9%** | **19.5%** | **27.9%** | **76/76** | **Meets both criteria** |
| Four-byte scorer | 37.3% | 43.9% | 35.3% | 41.1% | 75/76 | Kimi mixed reached 5.07% |

The **two-byte variant** is the most promising way to save additional
time. A 64 KiB pair table and a 64 KiB correction indexed by four bytes
handle ordinary long inputs. It won on first pass in all 12 larger
comparisons. The full pack actually grows from 2.0625 to 2.1875 MiB
because the original short path is still present. The accuracy cost
depends on the text.

| New inputs | Texts | Compact error | Two-byte error | Four-byte error | Two-byte first-pass speed vs exact |
|---|---:|---:|---:|---:|---:|
| Chat, half through 128 bytes | 1,536 | 3.13% | 3.70% | 4.16% | 9.97–13.51× |
| Mixed | 1,280 | 2.72% | 3.28% | 4.35% | 18.57–25.65× |
| Rust code | 171 | 2.23% | 1.99% | 2.12% | 58.42–73.69× |
| Serialized dialogues | 144 | 2.85% | 3.23% | 4.36% | 28.91–38.15× |

The 95% paired interval for the Rust improvement spans −0.03 to +0.49
percentage points. The small apparent improvement could be a tie. The
loss on mixed text is clearer, at 0.40 to 0.72 points. For dialogues,
the 95th percentile miss increases from 124 to 135 tokens.

On **isolated mixed calls** after 32 MiB of intervening reads, the two-byte
variant averaged 11.22–14.83× the speed of full Tocolo across the four
profiles. For GPT-5.5 the mean fell from 1,204 ns with Compact to 652 ns.
The median stayed at 417 ns and the 95th percentile fell from 5,042 ns
to 2,000 ns. Much of the value comes from speeding up the expensive tail.
The smaller chat panel reached only 4.44–6.11× in this test.

[Accuracy](../lab/cache/results/followup_accuracy.csv) ·
[Profiles](../lab/cache/results/followup_profiles.csv) ·
[Intervals](../lab/cache/results/followup_intervals.json) ·
[Timing and energy](../lab/cache/results/followup_first.csv) ·
[Single calls](../lab/cache/results/followup_isolated.csv)

## How small can the scorer get?

The [next experiment](../lab/cache/STANDALONE.md) removes the entire
short-word lookup and the larger fallback. [Plain](../lab/cache/plain.rs)
uses one or two signed corrections, plus a base score, for every two
adjacent positions. Only the inputs up to 128 bytes average both possible
alignments. The method still handles special runs and samples large
inputs. It shares those operations with Compact. No new language binding
or stable API is involved.

The [development screen](../lab/cache/results/plain_development.csv)
tested 23 layouts on four profiles before fitting the five finalists
on all 19 profiles. The middle column counts earlier profile and workload
combinations meeting 5% WAPE for ordinary texts over 512 bytes. The last
two columns give the worst WAPE across the 19 profiles after pooling texts
in each size band.

| Scoring tables per profile | Development passes | 513–4,096 bytes | Over 4,096 bytes |
|---|---:|---:|---:|
| 32 KiB | 217/247 | 4.75% | 3.40% |
| 48 KiB | 237/247 | 4.10% | 3.05% |
| 80 KiB | 221/247 | 4.61% | 3.52% |
| 96 KiB | 239/247 | 3.98% | 2.96% |
| 128 KiB | 246/247 | 3.94% | 2.90% |

The 32 and 48 KiB layouts drop the high bit of each base byte. Their
80 and 96 KiB counterparts keep it. All four use a 16 KiB correction
indexed by three bytes. The 48 and 96 KiB versions also use a 16 KiB
correction indexed by four bytes. In this screen an extra lookup
helped more than restoring those high bits. The 128 KiB version uses
two full bytes and a single, larger four-byte correction. It reproduces
the sixth draw's paired method over 512 bytes.

### What else is in the executable?

Each pack has eight bytes of overhead. There are additional shared costs
for code, input data and special cases. For instance, an independent
[Light-only command](../lab/cache/plain_cli.rs) linked 1,511,744 bytes of
older rates because it still uses some of them for runs. Extracting the
needed 13,312 bytes at compile time reduced the [stripped macOS executable](../lab/cache/results/linked.csv)
from 2,355,296 to 836,208 bytes, before any scoring pack. It retains
427,936 bytes of shared Unicode run tables. The equivalence test covers
every byte and all 26 registered families. The timing tests keep the
original run path. The file-size experiment establishes no speedup by
itself. Even the 128 KiB table alone would fill the nominal L1 data
capacity of a performance core here.

### First pass on the seventh draw

**Of the designs that passed, 128 KiB is the one to keep testing.**
We [froze the candidates](../lab/cache/plain_packs.json) before scoring
3,026 more strings. All 57,494 exact counts matched. Independent Python
arithmetic also reproduced all 287,470 estimates from the five small
scorers, including 259 sampled inputs per profile and scorer. The four
primary workloads contain 1,955 texts over 512 bytes. WAPE had to be at
most 5% in all 76 primary comparisons. Speed had to reach 10× against
exact counting on all 16 timed comparisons. The two shorter workloads
help find the limits of the method.

| Tables | WAPE passes | Worst WAPE | First pass vs exact | Time vs Compact | Energy vs Compact |
|---|---:|---:|---:|---:|---:|
| Segmented, 36 MiB | 76/76 | 2.81% | 5.3–22.3× | 217% more | 85% more |
| Compact, 2.06 MiB | 76/76 | 3.41% | 16.5–70.6× | Reference | Reference |
| 32 KiB | 73/76 | 5.32% | 20.1–90.9× | 15% less | 20% less |
| 48 KiB | 75/76 | 5.06% | 15.6–69.1× | 12% more | 10% more |
| 80 KiB | 73/76 | 5.36% | 25.0–110.0× | 31% less | 34% less |
| 96 KiB | 76/76 | 4.93% | 17.8–79.7× | 4% less | 6% less |
| **128 KiB** | **76/76** | **4.62%** | **24.7–106.9×** | **30% less** | **33% less** |

The last two columns are medians of 16 paired ratios. Each comparison
uses the median of nine order rotations per method. The 128 KiB design
beat Compact in 16 of 16 first-pass comparisons. Its worst single rotation
still reached 19.8× exact speed. Relative to Segmented, the median time
saving was 79%. After a 64 MiB read the 128 KiB design used 41% less time
than Compact. Even in repeated loops it saved 26%.

The smallest tables need more instructions. On 768 GPT-5.5 assistant
replies and forum posts, the 48 KiB design executed about 12,470
instructions per text versus 6,636 for 128 KiB, according to the
process counters. The 48 KiB loop folds the pair key and computes two
hashes. The 128 KiB version indexes the pair directly and computes one
hash. The time savings from shrinking the active tables have a limit.

| GPT-5.5 on those same 768 texts | First pass | Process energy | WAPE |
|---|---:|---:|---:|
| Full Tocolo | 5,659 ns | 31.63 µJ | 0% |
| Segmented | 962 ns | 4.76 µJ | 1.63% |
| Compact | 317 ns | 2.80 µJ | 2.60% |
| Plain 48 KiB | 337 ns | 2.89 µJ | 3.38% |
| **Plain 128 KiB** | **213 ns** | **1.75 µJ** | **3.35%** |
| Bytes ÷ 4 | 0.92 ns | Near the noise floor | 21.29% |

### Where the small scorer makes mistakes

| Workload | 128 KiB WAPE (95% interval) | Compact | Segmented | Bytes ÷ 4 | Profiles passing at 128 KiB |
|---|---:|---:|---:|---:|---:|
| Replies and forum posts | 3.21% (3.02–3.40) | 2.51% | 1.62% | 19.26% | 19/19 |
| Passages in seven languages | 3.27% (3.12–3.43) | 2.48% | 1.87% | 22.69% | 19/19 |
| Rust files from six crates | 2.67% (2.27–3.12) | 2.83% | 1.87% | 21.51% | 19/19 |
| Serialized dialogues | 3.31% (3.00–3.64) | 2.99% | 2.12% | 22.74% | 19/19 |
| Requests, 129–512 bytes | 4.52% (4.23–4.81) | 3.51% | 2.67% | 34.10% | 16/19 |
| Questions through 128 bytes | 7.83% (7.43–8.26) | 4.72% | 3.36% | 22.95% | 1/19 |

WAPE pools all 19 profiles. Short questions are a poor use case. Chinese
questions reached 10.35% at 128 KiB. Only 9 of 19 profiles passed the
question test even with Compact. On the longer passages the 128 KiB
scorer overestimated totals for all profiles. German and Spanish reached
4.56% and 4.74% pooled error. The 48 KiB version's single profile failure
was Command A+ on passages at 5.06%.

For **individual** passages, 5,098 of 16,853 estimates at 128 KiB
missed by over 5%. On one Rust file the estimate was 7,208 tokens for
8,064 actual. The largest overestimate was 32,314 against 30,810.
The paired interval for Compact minus 128 KiB on the Rust panel spans
−0.15 to +0.49 percentage points. Treat that difference as inconclusive.

[First passes](../lab/cache/results/standalone_first.csv) ·
[Errors](../lab/cache/results/standalone_accuracy.csv) ·
[Per profile](../lab/cache/results/standalone_profiles.csv) ·
[Intervals](../lab/cache/results/standalone_intervals.json) ·
[Languages and projects](../lab/cache/results/standalone_sources.csv) ·
[Worst misses](../lab/cache/results/standalone_extremes.csv)

### A single call after unrelated work

Here the caller already has a counter. Read 32 MiB of unrelated data
before **every** timed count. For each of the first 96 shuffled inputs
take the median duration over nine rotations, then average those medians.
The last column gives the range of speedups across the four profiles.
The timings in the other columns are for GPT-5.5.

| Text | Exact | Segmented | Compact | Plain 128 KiB | 128 KiB vs exact |
|---|---:|---:|---:|---:|---:|
| Replies and forum posts | 10.73 µs | 2.34 µs | 1.73 µs | **0.67 µs** | 16.0–21.4× |
| Passages | 35.79 µs | 2.01 µs | 1.39 µs | **0.57 µs** | 49.6–67.1× |
| Rust files | 50.76 µs | 5.62 µs | 3.84 µs | **1.12 µs** | 45.4–56.3× |
| Dialogues | 38.94 µs | 6.30 µs | 4.18 µs | **1.17 µs** | 32.7–40.3× |
| Requests | 3.08 µs | 0.76 µs | 0.65 µs | **0.36 µs** | 8.6–12.1× |
| Questions | 2.40 µs | 0.34 µs | 0.28 µs | **0.20 µs** | 11.9–14.4× |

The 128 KiB scorer reached 10× in 16 of 16 longer-text comparisons,
Compact in 10, and Segmented in 6. Median time saved versus Compact
was 67%, up from 30% on a first traversal. The 80 KiB version was
faster still on these GPT-5.5 rows but missed three accuracy targets.
For replies and posts, 128 KiB took 260 ns without a deliberate read,
318 ns after 8 MiB and 669 ns after 32 MiB. [All three settings](../lab/cache/results/standalone_isolated.csv)
include clock overhead. The bytes ÷ 4 control measured about 15 ns after
32 MiB on this panel. None of the figures include the unrelated read.

### How much of the table is active?

All four estimators below used **1,120,046 score lookups** to process
the same 768 replies and forum posts. Their addresses differed sharply.
The [address replay](../lab/cache/lines.py) also recomputed every estimate
for GPT-5.5 and checked it against the Rust results.

| Scorer | Median lines for one text | Distinct lines in first 16 texts | Distinct lines in all 768 | Active data | Pages |
|---|---:|---:|---:|---:|---:|
| Segmented | 691.5 | 6,279 | 47,020 | 5.74 MiB | 1,327 |
| Compact | 547.5 | 5,113 | 8,410 | 1.03 MiB | 68 |
| Plain 128 KiB | 354 | 612 | 730 | 91.25 KiB | 8 |
| Plain 80 KiB | 163 | 228 | 346 | 43.25 KiB | 5 |

A line is 128 bytes here. Pages are 16 KiB. These [modeled addresses](../lab/cache/results/lines.csv)
assume a page-aligned start for the scores, excluding the header. They
count a line once even if it gets evicted and reloaded. On all four
longer panels the 128 KiB version touched between 655 and 795 lines,
about 82–99 KiB. That makes a better fit in the 128 KiB L1 data cache
on this CPU plausible. Text, stack and other activity still share it.

### Can one answer serve every tokenizer?

Even an ideal model-independent estimate would fail the 5% goal on
each of these six workloads for at least one of the 19 profiles.
For a pair of tokenizers, add up the absolute difference between their
counts for each text. Divide by the sum of the two token totals.
By the triangle inequality, at least one tokenizer must see WAPE that
high if both get the same estimate. The [strongest pairwise lower bound](../lab/cache/results/profile_bound.csv)
ranges from 6.82% on requests to 32.58% on passages.

Even among just the four timed profiles, GPT-5.5 and Gemma 4 counted
333,417 and 399,240 tokens respectively on the Rust files. This gives
a floor of 8.98% on the worse of those two errors. Callers can select
the family once when constructing a counter and pass plain strings
after that. All families use the same code.

### Trying the scorer in Rust

[Pair128](../src/v3/pair128.rs) is the Rust version of the 128 KiB
prototype under the opt-in `experimental` feature. It borrows the
128 KiB plus an eight-byte header without copying, uses safe Rust and
allocates nothing per count. The [parity check](../lab/cache/pair_check.py)
matched **123,405 estimates** across the sixth and seventh draws,
synthetic runs and boundary cases. It checked the family, method, mode
and byte metadata as well. The earlier Compact and Segmented results on
the seventh draw stayed identical. The numbers above were measured on
the frozen prototype. To try the integrated version locally, see
[the example](../lab/cache/README.md#a-single-small-scorer-per-profile).
The coefficient files are development artifacts and stay outside Git.

### Loading the table for just one request

Compare construction plus one count. Start a clean process for each
input and method. Each cell is the median of 28 starts. The figures
for GPT-5.5 include reading the pack or touching the embedded weights,
but exclude launching the executable and reading and parsing the input.

| First request | Question | Passage | Dialogue |
|---|---:|---:|---:|
| Full Tocolo | 10.60 ms | 10.55 ms | 8.73 ms |
| Compact from file | 235 µs | 242 µs | 237 µs |
| Compact embedded | 35 µs | 72 µs | 69 µs |
| Plain 128 KiB from file | 41 µs | 42 µs | 42 µs |
| **Plain 128 KiB embedded** | **14 µs** | **16 µs** | **17 µs** |

Across the four timed profiles, the [startup results](../lab/cache/results/standlaunch.csv)
range from 13.7 to 18.5 µs with the 128 KiB pack embedded, versus 38.4
to 42.4 µs reading the file and 6.7 to 38.5 ms initializing full Tocolo.
Embedding defers some memory work until the first lookup. For example,
on GPT-5.5 passages median setup fell from 39.3 to 3.8 µs, while the
first count rose from 2.3 to 11.8 µs. The combined time is the right
comparison for a new process. Filesystem pages could already be resident.

If a service already has a loaded exact counter, that millisecond cost
is gone. Counting one short question exactly can take less time than
initializing Light. Embed a fixed family or keep the table alive across
many calls if startup matters. The [scheduling note](../lab/cache/STANDALONE.md#startup-scheduling-note)
explains why we restarted all 4,704 launches with a 6 ms gap outside
the timers. The partial schedule is excluded.

### What if the application still needs exact answers?

Try a collection of candidate texts. If an estimate exceeds **110%
of the raw token cap**, skip that candidate. Check every survivor
exactly before accepting it. This protects against accepting an
oversized text and can reject useful inputs. Don't use this shortcut
when every valid item matters.

[The timing loop](../lab/cache/filter.rs) includes both the 128 KiB
estimate and any exact check. The counter for full Tocolo is already
loaded. In the **count** task the caller needs the exact count of
every accepted text. The baseline calls `text_tokens` for each item.
In the **fits** task only the decision matters. The baseline calls
`Counter::fits`, which can stop early.

These are median first-pass speedups over the appropriate baseline
across four timed profiles. A number below 1× means checking everything
exactly was faster. Skips and lost fits use all 19 profiles. An input
can count once per profile. Energy savings are median reductions in
estimated process energy for the count task.

| Input | Cap | Skipped | Valid fits lost | Count speed | Fits speed | Count energy saved |
|---|---:|---:|---:|---:|---:|---:|
| Questions | 32 | 1.5% | 0 / 10,472 | 0.97× | 0.95× | −7% |
| Requests | 128 | 0.2% | 0 / 9,606 | 0.96× | 0.96× | −7% |
| Replies and forum posts | 256 | 47.4% | 7 / 6,891 | **2.56×** | **1.96×** | 61% |
| Replies and forum posts | 512 | 10.3% | 4 / 12,744 | 1.25× | 1.16× | 13% |
| Passages | 256 | 36.1% | 13 / 9,991 | 1.73× | 1.51× | 48% |
| Passages | 512 | 8.7% | 1 / 15,031 | 1.08× | 1.07× | 9% |
| Rust files | 2,048 | 49.6% | 0 / 995 | **4.25×** | **2.83×** | 82% |
| Rust files | 4,096 | 23.2% | 0 / 1,523 | 1.81× | 1.69× | 61% |
| Dialogues | 2,048 | 9.6% | 0 / 3,224 | 1.14× | 1.09× | 12% |

On GPT-5.5 replies and posts at 256 tokens, exact counting averaged
7.31 µs per candidate. With the filter it took 2.86 µs, including
survivors. Process energy fell from 18.09 to 7.39 µJ per candidate.
At this cap the count speedup across the four profiles ranged from
2.52× to 2.69×. The bytes ÷ 4 filter was faster still at 3.88× median
speed, but discarded **815** valid cases versus seven with 128 KiB.
Compact gave 2.42× and lost none on this panel. On passages at the
same cap Compact lost six, so that zero is no guarantee.

Skipping an expensive file can save disproportionately more work than
skipping a short text. On the other hand, with almost all candidates
under budget, the estimator is an extra pass. Several smaller gains
reversed in individual rotations. Use the exact API when enforcing limits
or if the rejected candidates would be expensive to replace.

[All decision counts](../lab/cache/results/filter.csv) ·
[Timings including fallback](../lab/cache/results/filter_timing.csv) ·
[Workloads and protocol](../lab/cache/STANDALONE.md#application-check)

### When do more threads help?

**Keep one count serial. Use an existing pool for large batches when
elapsed time matters.** The 128 KiB loop finishes most small batches
before the scheduling cost pays off. A full tokenizer does more work
per item, so it benefits from batching sooner.

The [Rust batch comparison](../lab/cache/batch.rs) returns an ordered
vector of all counts, including the cost of allocating and releasing
the vector. All processes already have a four-worker pool. Each entry
below is the median of 16 ratios on longer workloads and timed profiles.
For full Tocolo, compare `text_batch` with a loop over `text_tokens`.
For the Light prototype, compare Rayon with a serial loop. The baseline
is each implementation's **own serial loop**.

| Counter and batch size | Faster with the pool | Elapsed time with pool | Process CPU time with pool | Estimated energy with pool |
|---|---:|---:|---:|---:|
| Full, 16 | 16/16 | 39% of serial | 135% | 115% |
| Light 128 KiB, 16 | 5/16 | **168% of serial** | 665% | 400% |
| Full, whole collection | 16/16 | 28% of serial | 111% | 94% |
| Light 128 KiB, whole collection | 16/16 | **36% of serial** | 159% | 132% |

Whole collections contain 108–887 texts each. At that size the median
speedup for Light from using the pool was 2.76×. Compared with full
Tocolo's **batch** API, parallel Light was 15.2–70.6× faster, with a
median of 23.1×. In batches of 16, even serial Light reached 10× the
speed of the full batch API in only 8 of 16 comparisons.

For example, here are the same 768 GPT-5.5 replies and posts in two
arrangements. Each cell gives the wall time **per text** and estimated
process energy per text. All methods materialize a vector.

| First pass | Full serial | Full batch | Light serial | Light parallel |
|---|---:|---:|---:|---:|
| 48 batches of 16 | 6,536 ns, 17.54 µJ | 2,894 ns, 26.80 µJ | **311 ns, 0.82 µJ** | 682 ns, 4.06 µJ |
| One batch of 768 | 6,514 ns, 17.68 µJ | 1,956 ns, 16.37 µJ | 327 ns, 0.79 µJ | **113 ns, 1.03 µJ** |

A shorter wall time can involve more CPU work. Process counters include
the pool threads, including any spinning, and harness communication.
The elapsed timer covers the Rust vector operations. Compare numbers
within this [batch experiment](../lab/cache/results/ordered_timing.csv).
A different worker process or power state can also change the absolute
energy and elapsed times. The data do not establish a universal batch
size at which to switch.

## Can we spend less work per input or correct the bias?

The [eighth draw](../lab/cache/BALANCE.md) tested two independent
changes. Each uses the integrated Rust Pair128 scorer. One replaces its
base scores with scores trained to reduce systematic errors. The other
retains the original weights and halves the payload limit from 4/8/16 KiB
to 2/4/8 KiB for progressively larger inputs. Neither adds a new public
mode. The smaller budget changes only counts above 2,055 bytes.

We [reserved](../lab/cache/balance_inputs.json) 3,681 texts and fixed
the scoring variants in `ace91b2` before labeling. Every one of the
69,939 independent counts matched pinned Tocolo. The default sampled API
used its exact fallback on all of them. Independent integer arithmetic
matched each Pair128 variant on all 3,638 ordinary texts per profile,
including every longer text. The other 43 short commands are included
in the results. The quicker budget sampled 396 inputs instead of 238.

### Accuracy on 1,399 longer inputs

The first three error columns give **equal weight to each of 76
workload and tokenizer pairs**. For WAPE, divide total absolute error by
total reference tokens per pair, then average those percentages.
For the bias column, find the error in each pair's predicted total as a
percentage of its true total. Take its magnitude, then report the median.
The final column counts individual inputs underestimated by more than
10% across all 26,581 estimates. Every longer input had at least 20
reference tokens.

| Method | Mean WAPE | Worst WAPE | Median absolute bias | Large undercounts |
|---|---:|---:|---:|---:|
| Full Tocolo, regular or default sampled | 0% | 0% | 0% | 0 |
| Segmented | 1.75% | 2.64% | 0.71% | 14 |
| Compact | 2.32% | 4.00% | 1.03% | 6 |
| Pair128 | 2.62% | 3.80% | 0.90% | 97 |
| Pair128 with adjusted scores | 2.52% | 3.76% | 0.63% | 151 |
| Pair128 with half the budget | 2.93% | 4.05% | 0.78% | 92 |
| UTF-8 bytes ÷ 4 | 19.04% | 35.83% | 16.84% | 1,757 |
| Unicode scalar values ÷ 4 | 20.40% | 53.84% | 16.81% | 4,189 |

All three Pair128 versions met the 5% workload target in 76/76 cases.
**Recalibration helped some kinds of text more than others.** On
dialogues it reduced pooled WAPE by 0.46 percentage points (paired 95%
interval 0.36–0.57). On multilingual articles it cut overall bias from
+1.11% to +0.36%, yet the change in absolute error was inconclusive.
On forum posts it made absolute error slightly worse. The overall rate
of large undercounts rose from 0.365% to 0.568%. The increase of 0.203
points passed the preset 0.25-point tolerance, but the article rate
more than doubled from 0.50% to 1.12%.

With half the budget, WAPE on dialogues increased by 0.79 points (95%
interval 0.43–1.15). For Rust the interval includes zero. The number
of individual misses over 5% in either direction rose from 3,785 to
4,332. One Rust file had 20,996 reference tokens. Pair128 estimated
18,735, the adjusted scores gave 18,934 and the smaller budget 18,705.

### Shorter diagnostics

The table pools tokens over 19 profiles within each workload. Here
the half-budget variant always matches the original.

| Raw input | Original Pair128 | Adjusted Pair128 | Compact | Segmented | Bytes ÷ 4 |
|---|---:|---:|---:|---:|---:|
| 106 requests | 5.07% | 4.65% | 3.24% | 2.69% | 35.05% |
| 640 SQL records as JSON | 3.93% | 3.97% | 5.78% | 2.71% | 10.99% |
| 64 commands in 24 languages | 6.27% | 6.39% | 3.06% | 2.40% | 29.42% |

The adjusted version passed 5% on 16 profiles for requests versus 10
for the original. Both passed on all 19 profiles for SQL and only
three for commands. That variation matters when choosing a counter
for a new source of text. The article panel covers six languages and
has no German examples left after excluding the earlier draws.

[Long-text comparison](../lab/cache/results/balance_summary.csv) ·
[All panels](../lab/cache/results/balance_accuracy.csv) ·
[Profiles](../lab/cache/results/balance_profiles.csv) ·
[Paired intervals](../lab/cache/results/balance_intervals.json) ·
[Languages and projects](../lab/cache/results/balance_sources.csv) ·
[Extremes](../lab/cache/results/balance_extremes.csv)

### Would I change the coefficients?

**Keep the original scores for now.** The new scores reduced average
absolute error and produced more serious underestimates. In a [follow-up
bootstrap](../lab/cache/results/balance_uncertainty.json), resampling
strings within each primary panel and keeping their profiles together,
the 95% interval for the reduction in mean WAPE was 0.055–0.158 percentage
points. For the increase in large undercounts the interval was 0.098–0.324
points. That spans the 0.25-point tolerance. The original caused a large
undercount on at least one profile for 23 distinct texts. The adjustment
fixed one of those and introduced eight new ones. These 4,000 resamples
describe variation within the measured sources.

I also checked whether the two changes worked well together. This
[exploratory replay](../lab/cache/results/cross.csv) uses the seventh and
eighth draws after seeing their results. It tests accuracy only. A Rust
worker and an independent calculation agreed on all four combinations
for 3,354 longer strings and 19 profiles. The four versions all cleared
5% WAPE on all 152 profile and workload pairs.

| Change from Pair128 | Mean WAPE | Worst WAPE | Individual misses over 5% | Underestimates over 10% |
|---|---:|---:|---:|---:|
| None | 2.89% | 4.62% | 13,130 | 191 |
| Adjusted scores | 2.75% | 4.43% | 12,012 | 338 |
| Half the budget | 3.11% | 4.62% | 13,988 | 190 |
| Both | 3.02% | 4.45% | 12,929 | 337 |

Each row contains 63,726 estimates. The adjusted scores trade the same
kind of error at either budget. Combining them with the smaller sample
does little for the risk of undercounting. The combined row has no
independent speed measurement.

### How fast is the integrated Rust counter?

On the [eighth draw](../lab/cache/results/balance_first.csv),
**Pair128 was 23.1–87.8× faster than full Tocolo** on all 16 longer
comparisons. The slowest individual rotation was still 22.2× faster.
Median first-pass time fell by 78.4% versus Segmented and by 30.9%
versus Compact. Estimated process energy fell by 63.2% and 32.4%
respectively. Relative to full Tocolo the median energy saving was
96.9%. As before, these are medians over matched comparisons, with
each profile and workload getting equal weight.

Here is one tokenizer, GPT-5.5. The entries are first-pass **nanoseconds
per text**, after loading the counter. For example, 4,389 ns means
about 4.4 µs. Each method ran on the same inputs in a fresh process.
The table gives the median over nine order rotations.

| Counter | Forum posts | Articles | Rust files | Dialogues |
|---|---:|---:|---:|---:|
| Full Tocolo | 4,389 | 16,461 | 44,302 | 24,115 |
| Full Tocolo sampled, defaults | 4,594 | 17,244 | 43,810 | 25,558 |
| Segmented, 36 MiB | 828 | 1,007 | 3,722 | 3,041 |
| Compact, 2.06 MiB | 274 | 325 | 1,074 | 1,007 |
| **Pair128** | **181** | **214** | **765** | **803** |
| Pair128, adjusted scores | 182 | 212 | 771 | 801 |
| Pair128, half the budget | 186 | 220 | **580** | **446** |
| Unicode scalar values ÷ 4 | 49 | 60 | 379 | 237 |
| UTF-8 bytes ÷ 4 | 1.0 | 1.2 | 2.1 | 1.5 |

Halving the payload budget **passed the speed test**. It saved a
median 36.2% of the time, 45.8% of the instructions and 40.5% of the
energy on the eight code and dialogue comparisons. It saved time on
all eight. On GPT-5.5 dialogues the energy estimate fell from 5.92 to
3.22 µJ per text. The time saving persisted after 64 MiB of intervening
reads (33.1%) and in sustained repetition (43.0%) across those same
eight comparisons.

The smaller budget took 3.1% more time on the eight forum and article
comparisons. Most of those texts were short enough to read in full, and
the shorter sample can introduce block selection and scaling where a
linear pass used to suffice. Its overall mean WAPE rose from 2.62% to
2.93%. Keep this as a bulk option in the lab. The adjusted weights
changed median time by only 0.13%, consistent with using identical code.
All three versions cleared 10× in all 16 longer comparisons.

## Is there a simpler, faster inner loop?

**Keep the current loop.** The working set mattered much more on this
machine than saving a few instructions once the working set was small.
This [input load experiment](../lab/cache/STANDALONE.md#do-we-still-need-wide-loads)
uses the seventh draw as development data. All five [variants](../lab/cache/reads.rs)
returned the same counts as integrated Pair128 in 133,855 checks each
across 19 profiles. This includes both draws and the boundary and run
tests. All versions access the same scores and sample the same positions.

Here each comparison is against **integrated Pair128 in the same binary**.
The percentages express the amount of work saved. Negative savings mean
a variant cost more. Use the median of 16 paired comparisons on longer
texts. To warrant testing again we required a 5% time saving, wins in
12 of 16, and no increase in median estimated energy.

| How Rust reads the input | First-pass wins | Time saved | Instructions saved | Energy saved | Time saved after 64 MiB |
|---|---:|---:|---:|---:|---:|
| Four-byte window iterator | 0/16 | −77.9% | −93.7% | −103.1% | −74.2% |
| Independent four-byte reads | 7/16 | −3.4% | 5.3% | −0.5% | −0.8% |
| Start the eight-byte read one byte later | 7/16 | −5.2% | 5.3% | 6.8% | −2.9% |
| Three keys per eight-byte read | 8/16 | 0.1% | 5.5% | 3.5% | −2.0% |
| Join keys across neighboring words | 6/16 | −1.1% | 5.5% | 4.0% | −2.1% |

For instance, on the GPT-5.5 posts and replies, the unrolled variants
each used about 6,276 instructions per text versus 6,643 in the original.
The standard iterator took about 12,539. Instruction counts alone do
not tell us how many cycles the processor needs. Even the best time
saving on short questions was about 4%. All five versions were slower
on the 129–512 byte requests.

Power state and scheduling can change between experiments. Even on the
same posts and replies, this worker measured 283 ns and 0.98 µJ for
Pair128 and 7,043 ns and 17.98 µJ for full Tocolo. The earlier prototype
comparison measured 213 ns and 1.75 µJ versus 5,659 ns and 31.63 µJ.
The within-run speedups were 24.9× and 26.6× respectively. Use the
[paired results](../lab/cache/results/reads_timing.csv) to evaluate a
change. The difference between the two worker runs cannot establish
a regression or an energy improvement.

## What happens once full Tocolo starts sampling?

We put two built-in full Tocolo sampling policies in the same worker
as Light. Both use the pinned `estimate_sampled` API. The defaults
start with 32 windows of 1,024 bytes, which must fit inside a quarter
of the effective input with room to spare. That makes **131,076 bytes**
the earliest possible switch. With eight 128-byte windows the first
eligible size is 4,100 bytes. These thresholds explain why the normal
and sampled APIs took similar time in the earlier tests.

The [size diagnostic](../lab/cache/SCALE.md) reuses prefixes of streams
of dialogue, code, prose and everyday text. Some slices overlap and
some cut sentences. We checked 2,248 of these slices and the four
primary panels of the eighth draw across all four timed profiles.
Full Tocolo matched the independent references in 14,588 comparisons,
including 5,596 repeated checks on the eighth draw.

Here the percentages are WAPE pooled over the four profiles. The
normal full counter has 0% error. Each **exact** entry means the
sampler took its exact fallback for every string. At the other
requested sizes it sampled every string.

| Requested size | Texts | Default sampler | Eight smaller windows | Segmented | Pair128 | Half budget | Bytes ÷ 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 B | 512 | Exact | Exact | 3.88% | 7.15% | 7.15% | 20.94% |
| 256 B | 512 | Exact | Exact | 2.88% | 5.50% | 5.50% | 20.28% |
| 1 KiB | 512 | Exact | Exact | 1.99% | 3.72% | 3.72% | 19.24% |
| 4 KiB | 512 | Exact | Exact | 1.40% | 2.84% | 3.43% | 17.43% |
| 16 KiB | 128 | Exact | 4.69% | 1.88% | 3.25% | 3.60% | 15.90% |
| 64 KiB | 32 | Exact | 5.33% | 1.46% | 2.31% | 2.90% | 15.47% |
| 128 KiB | 16 | Exact | 6.26% | 1.04% | 1.89% | 2.55% | 15.95% |
| 256 KiB | 12 | 1.81% | 8.14% | 1.49% | 2.93% | 2.81% | 12.87% |
| 512 KiB | 12 | 0.75% | 6.64% | 1.78% | 2.80% | 3.10% | 12.83% |

The **default full sampler was more accurate than Pair128** when
it actually sampled. The smaller sampler was less accurate on all
five size panels where it sampled. Only twelve slices support each of
the two biggest comparisons. Treat these as examples of the tradeoff,
with no expectation of that exact gap on a new document.

On the eighth-draw forum posts and multilingual articles, both
full options still used the exact fallback throughout. On Rust files
the smaller sampler counted 120 of 312 cases exactly, with 3.51%
WAPE overall versus 2.51% for Pair128. On dialogues it counted 4 of
768 exactly, with 3.26% WAPE versus 2.84% for Pair128.
See [the per-profile errors](../lab/cache/results/scale_profiles.csv).

### First-pass time by size

All times here are **microseconds per text** for GPT-5.5. An initialized
pool of four workers was available to full Tocolo. It can parallelize
some operations internally. Light used one thread per text. These numbers
are from the same build and order rotations, with setup and input parsing
excluded. A time of 0.194 µs means 194 ns.

| Size | Exact | Default sampler | Eight small windows | Segmented | Pair128 | Half budget |
|---|---:|---:|---:|---:|---:|---:|
| 64 B | 1.08 | 1.11 | 1.17 | 0.244 | 0.045 | 0.048 |
| 256 B | 3.71 | 3.86 | 3.85 | 0.385 | 0.064 | 0.072 |
| 1 KiB | 13.5 | 14.4 | 13.4 | 1.38 | 0.194 | 0.196 |
| 4 KiB | 47.2 | 47.2 | 50.2 | 3.28 | 0.718 | 0.609 |
| 16 KiB | 188.6 | 199.8 | 25.3 | 5.39 | 1.08 | 0.633 |
| 64 KiB | 580.2 | 615.9 | 28.0 | 14.76 | 2.37 | 4.20 |
| 128 KiB | 647.7 | 674.5 | 29.2 | 21.07 | 3.93 | 7.26 |
| 256 KiB | 1,026 | 241 | 32.4 | 31.59 | 15.65 | 9.33 |
| 512 KiB | 1,647 | 557 | 33.6 | 34.06 | 17.30 | 9.21 |

Against the **default full sampler** the 128 KiB scorer achieved
10.7–17.4× at 256 KiB and 19.6–38.2× at 512 KiB across the four
profiles. Against the **smaller sample** the ranges narrowed to 1.5–2.5×
and 1.4–2.1×. At 512 KiB for GPT-5.5 estimated process energy was
24,865 µJ for full counting, 5,754 µJ for default sampling, 84 µJ
for the smaller sample, and 25 µJ for Pair128. This test includes any
worker threads in those estimates.

On the eighth-draw Rust panel Pair128 was 13.1–15.7× faster than full
Tocolo with eight small windows. On dialogues it was 7.9–9.0× faster.
The smaller full sample does give applications that already ship Tocolo
a way to reduce costs without adding another dependency. Its accuracy
depends on how representative those eight windows are.

### Why did reading less take longer?

At 64 KiB the half-budget version used about 22,200 instructions versus
43,000 for the original. Yet it took **4.19 µs versus 2.38 µs** on a
first pass, taking the median of the four profiles. On a second pass
it took 1.82 µs versus 2.16 µs, turning the result around. After a
64 MiB read it was slower again, at 5.43 µs versus 2.21 µs.

Both use identical scoring tables. Their sampled blocks on ordinary
64 KiB inputs are spaced about 512 and 256 bytes apart respectively.
A larger spacing can make it harder to fetch input in time. The
[measurement](../lab/cache/results/scale_first.csv) motivates testing
the order of those reads. It does not identify a particular hardware
mechanism.

## Can we get the same counts with cheaper reads?

**Yes, when sampled blocks are far apart.** We can keep every
prediction intact. Instead of reading one block and doing all its
score lookups before reading another, first load a group of 16
blocks. This allows the processor to work on several independent
addresses at once. We did not measure individual cache misses.

The [experiment](../lab/cache/GATHER.md) kept the weight tables,
sample locations, budgets and arithmetic fixed. Each of eight versions
matched the original implementation in all 15,940 comparisons, including
edge cases. We defined widely spaced samples in advance as 256 and
512 KiB texts at either budget, and 64 and 128 KiB texts at half
budget. These have roughly 512 bytes or more between block starts.

| Read order | Faster on first pass | Time saved | Energy saved | Time saved after 64 MiB of other reads |
|---|---:|---:|---:|---:|
| Copy 16 blocks before scoring | 24/24 | 58.2% | 28.7% | 56.3% |
| Same offset in all 16 blocks | 24/24 | 33.8% | 5.0% | 32.6% |
| Read both ends of all 16 blocks first | 24/24 | 59.8% | 32.2% | 57.6% |
| Keep a rolling queue of 16 blocks | 24/24 | 38.8% | 13.6% | 24.4% |

Medians are over [paired comparisons](../lab/cache/results/gather_first.csv)
with the unchanged loop for the same budget, workload and profile.
At 512 KiB with the ordinary budget the median of four profile times
fell from 17.41 µs to **6.71 µs** when we loaded the ends early.
This method used **9.5% more instructions** across the wide comparisons
but took 60.5% fewer cycles. With at most 10% background load, the
22 qualifying comparisons still showed a 59.1% median time saving.

**More closely spaced samples gave a different answer.** Reading the
ends first saved just 0.2% across the 16 KiB comparisons at both
budgets and the 64 and 128 KiB comparisons at normal budget. At
64 KiB with the normal budget it took 7.3% longer. At half budget on
that same size the time fell from 4.14 to 1.73 µs. Across the Rust
and dialogue panels with both budgets it saved 8.6%. This motivated
[a separate test on agent requests](../lab/agent/ARRIVAL.md)
that switches read order based on spacing.

### Did it work on full agent requests?

**It helped on real search requests, but neither switching rule met
every requirement.** This [replication](../lab/agent/ARRIVAL.md)
tested the `all4-1` coefficients on 32 coding histories and two sets
of 32 search histories. It also compared six different length cuts
on separate search texts. All 4,608 estimates from six read orders
matched the normal predictions exactly. The exact counts matched
independent labels. The four timed profiles here are GPT-5.5,
Gemma 4, Llama 4 and Qwen 4. These inputs were new to the timing
comparison. We already knew the accuracy on the full requests.

| Median time saved versus the same counter | Search | Coding | 112–448 KiB | 48 and 80 KiB |
|---|---:|---:|---:|---:|
| Copy blocks above the spacing threshold | 45.9% | 18.3% | 55.1% | −5.9% |
| Read ends above the spacing threshold | 44.6% | 16.1% | 58.1% | −5.1% |
| Always copy sampled blocks, exploratory | 53.3% | 24.9% | 57.9% | 24.8% |
| Always read both ends, exploratory | 52.2% | 28.0% | 57.2% | 16.0% |

The two primary candidates switched at an average spacing of 384
bytes. Both won all eight search comparisons, saving 19.4% and
21.9% of median relative process energy respectively. Both also
exceeded the allowed 5% slowdown on the smaller inputs, where they
did the usual arithmetic. The slowdown narrowed to 3.4% and 4.3%
on the subset with at most 10% background activity. None of the
eight search comparisons had three rotations under that stricter
cutoff. We kept the original and did not proceed with [the proposed
linked test of the switching rules](../lab/agent/LINKED_READS.md).

The unconditional copy is interesting because at **80 KiB**, an
average sample spacing of 320 bytes, it reduced time by 47.8%. At
48 KiB it cost 2.2% more. On search JSON the median time across
profiles fell from 9.00 to 4.49 µs. On the second search panel with
literal tool results it fell from 11.43 to 5.24 µs. The gain comes
from how we fetch the same bytes. There is no accuracy trade.

These [396 rotations](../lab/agent/results/arrival/guard.csv) were
separate from the cache study. We discarded 162 attempts, including
36 on interrupted runs that could not be attributed to the next
completed rotation. We also set aside a [partial schedule](../lab/agent/ARRIVAL.md#resolution-of-the-length-only-control)
with 31 complete rotations and five rejections because a length-only
measurement fell below clock resolution. Only the byte-length heuristic
uses batched throughput in this comparison. The other measurements
use a single traversal at a time.

[Lengths and number using grouped reads](../lab/agent/results/arrival/inputs.csv) ·
[Time, energy and errors](../lab/agent/results/arrival/arrival_first.csv) ·
[Lower background load](../lab/agent/results/arrival/sensitivity.csv)

### Does copying sampled blocks help in the Rust library?

We [specified a new test](../lab/agent/STAGED.md) for one candidate.
Whenever Pair128 samples, fetch 16 blocks before scoring them in
order. Each block has 32 payload bytes plus six bytes of context.
This uses 608 bytes of temporary storage on the stack. It leaves
the score tables, sample positions, rounding and stream updates
unchanged. The previous and candidate crates agreed on counts and
metadata in [all 27,911 comparisons](../lab/agent/results/staging/parity.csv)
across 19 profiles. These are checks for equivalent output, independent
of the accuracy of that output.

The new timing inputs included 32 more coding histories, 32 more
search histories in JSON and 32 others with literal tool results.
We also used length cuts on separate search histories and the earlier
size controls. The larger cuts can share text. This measures first
passes on panels of requests with the counter loaded. It excludes
loading the pack and constructing requests.

**Keep the previous Rust scorer.** Copying every group substantially
improved long requests. But closely spaced samples used 8.5% more
estimated process energy, exceeding the predeclared 5% ceiling.

| Panel | Faster pairs | Time saved | Energy saved | Time saved at ≤10% background CPU |
|---|---:|---:|---:|---:|
| 256 bytes and 4 KiB, unsampled | 2/8 | −1.1% | 0.4% | −0.7% |
| 16, 48, 56 and 64 KiB | 13/16 | 3.8% | −8.5% | 3.0% |
| 72, 88, 104, 224 and 288 KiB | 18/20 | 51.3% | 16.6% | 51.0% |
| Coding JSON | 4/4 | 35.6% | 8.5% | 35.6% |
| Search JSON and literal | 8/8 | 48.1% | 17.9% | 47.1% |

Each pair uses the same panel and profile. Compare medians from
12 alternating process pairs, then take the median fraction saved.
All 56 pairs had at least three qualifying rotations for the stricter
CPU check. The [load monitor](../lab/agent/results/staging/guard.csv)
rejected eight attempts. All 672 retained rotations showed zero
competing builds or tests.

The median across four profiles went from **5.84 to 3.74 µs** on
coding requests, **10.54 to 5.43 µs** on search JSON, and **10.13
to 5.31 µs** on search with literal messages. The median across
profiles slowed by 0.8% at 256 bytes, 4.8% at 4 KiB, 0.7% at 64 KiB
and 4.7% at 72 KiB. One 48 KiB profile was 0.06% slower.
At 72 KiB the two slowdowns were 10.8% and 14.2%.

The copy took about 11% more instructions on the sampled panels.
That price buys very different results depending on how long the CPU
would otherwise wait for data. For wide samples the measured cycles
fell 47.9%, compared with just 3.0% for closely spaced samples. The
wide speedup persisted after 64 MiB of unrelated reads, with 53.6%
of the time saved. Small energy differences deserve caution. On the
closely spaced inputs, splitting by launch order gave 2.4% energy
saved with the original first and 18.6% extra with the copy first.
We retained the balanced decision rule.

[Paired measurements](../lab/agent/results/staging/times.csv) ·
[Reproduction and candidate revision](../lab/agent/README.md#test-the-read-order-in-the-rust-library)

### Can we reduce the cost of fetching the samples?

We [tested a different implementation](../lab/agent/SCALED.md).
The original sample location is the whole part of a fractional
position times the unused length. The denominator is a power of two.
Represent the fraction in 64 bits, multiply once and take the upper
64 bits. This removes the variable shift of the full product while
keeping the original location. We also start each copied block one
byte later, where the first lookup begins. Eight overlapping reads
cover all 16 scores in 36 bytes. A group of 16 uses **576 bytes**
on the stack, down from 608.

[All 27,911 comparisons](../lab/agent/results/scaled/parity.csv)
agreed with the previous Rust counter across 19 profiles. The unit
tests compare the two position calculations all the way up to the
largest representable input to the calculation. They also check
the complete scorer against a separate scalar implementation.
We retained the earlier size controls and used different final
requests from 32 coding, 32 JSON search and 32 literal search
histories. Some search histories contributed to earlier length cuts.

The extra instructions on the 36 fixed-size sampled comparisons
fell from **10.9% to 3.3%**. We met both the first-pass time and
energy goals for the closely spaced samples. We **kept the
original scorer** because the unsampled controls exceeded the
allowed 5% increase in estimated process energy.

| Panel | First-pass wins | Time saved | Energy saved | Time saved at ≤10% background CPU |
|---|---:|---:|---:|---:|
| 256 bytes and 4 KiB, unsampled | 5/8 | 6.0% | −6.4% | 6.3% |
| 16, 48, 56 and 64 KiB | 16/16 | 7.7% | −4.5% | 9.2% |
| 72, 88, 104, 224 and 288 KiB | 19/20 | 52.6% | 17.8% | 53.0% |
| Coding JSON | 4/4 | 12.5% | −1.3% | 10.6% |
| Search JSON and literal | 8/8 | 53.1% | 21.9% | 52.2% |

On search JSON, the median across four profiles went from **9.12
to 4.68 µs**. On search with literal messages it went from **13.17
to 5.57 µs**. The coding panel had shorter requests than in the
earlier comparison. Its median went from 2.89 to 2.52 µs. All
14 panels had positive median first-pass time savings. Four
individual comparisons were slower. The two at 256 bytes took
1.1% and 0.4% more time, one at 4 KiB took 10.7% more and one
at 72 KiB took 8.3% more. After unrelated reads, 72 KiB was
31.9% slower, even though that size saved 6.2% on first pass.

**Interpret the energy result cautiously.** Unsampled inputs never
execute the new loop. There we saw 0.14% more instructions and
0.18% fewer cycles. With the original launched first, the candidate
took 10.9% longer and used 11.6% less energy. Launched first itself,
it took 10.3% less time and used 12.4% more energy. The closely
spaced and coding comparisons also exceeded the energy allowance
in the latter order. The wide and search benefits survived either
order. On search alone, time savings were 52–56% and estimated
energy savings were 8–33%. All 56 comparisons qualified for the
stricter background check. We rejected 22 attempts in addition to
the 896 accepted rotations.

[Paired results](../lab/agent/results/scaled/times.csv) ·
[Launch order](../lab/agent/results/scaled/order.csv) ·
[CPU log summary](../lab/agent/results/scaled/guard.csv) ·
[Reproduction](../lab/agent/README.md#repeat-with-scaled-sample-positions)

### Does launch order matter even for identical code?

**Yes.** In [this control](../lab/agent/PLACEBO.md), A and B were
two labels for the **same** prior executable, same method, same
inputs and same weights. We alternated which came first. In the
following table, positive numbers mean more time or energy. Each
column is a median of paired relative differences by profile and
input panel.

| Input | Second vs first, time | Second vs first, energy | B vs A alternating, time | B vs A alternating, energy |
|---|---:|---:|---:|---:|
| 256 bytes and 4 KiB | +7.6% | −8.4% | −0.2% | +0.4% |
| 64 KiB | +9.4% | −9.0% | −1.9% | +0.2% |
| Search JSON | −0.8% | +23.2% | −0.02% | +2.6% |

We saw effectively identical instruction counts under either label.
[All 256 rotations](../lab/agent/results/placebo/guard.csv) passed
the host checks. We discarded 10 more attempts. Alternating the order
helped considerably. On the unsampled inputs **none** of the eight
alternating energy comparisons between identical methods differed by
more than 5%. This cannot establish that the 6.4% increase in the
preceding experiment was due solely to the measurement setup.

For a secondary calculation, compute a candidate-to-original ratio of
median costs within each launch order and take the geometric mean of
the two ratios. This gives the two orders equal weight even with
different baseline costs. On the unsampled comparisons the difference
between identical labels became +0.3% time and +1.2% energy. Applying
the same calculation to the scaled candidate above gave −0.2% time
and −0.4% energy at those sizes. The energy change on close samples
was +4.1%. On search the measured savings remained large at 53.9% time
and 20.1% energy. Since we chose this analysis after observing the
earlier results, we left the original decision in place. A future
replication should specify how to balance launch order before timing.

[Identical-code results](../lab/agent/results/placebo/pairs.csv) ·
[Reproduction](../lab/agent/README.md#check-the-effect-of-launch-order)

## How did we control for other work on the Mac?

Every timing accepted in the cache study had a 30-second lead-in with **no observed
compiler or competing Tocolo build or test**. The [host observer](../lab/climb/quiet.py)
sampled aggregate CPU load and process counts. The guard also required
at most 15% host load for the final three seconds and at most 18%
background load throughout each rotation. It credited only observed CPU
time of the benchmark worker across adjacent readings. An overlap,
a busy sample or a coverage gap above 0.60 s discarded the entire
rotation, including all competing methods. No other builds were stopped
or rescheduled.

We [rechecked the observer trace](../lab/cache/guard_report.py)
independently. Across **3,367 accepted timing trials**, none showed
a competing build or test. The maximum observed gap was 0.330 s and
peak background CPU use was 17.98%. The reports record 130 discards, with
one further rejection before an interruption in the grouped reads study.
The [two incomplete launch schedules](../lab/cache/STANDALONE.md#startup-scheduling-note)
were also set aside, including 101 otherwise valid rotations and
75 rejected attempts. The reruns used the same load thresholds and
waited between independent processes outside the timers.

**Would a tighter cutoff change the result?** Recalculate first-pass
ratios using only rotations with at most 10% background load throughout.
Require at least three qualifying rotations per comparison. For the
128 KiB prototype all 16 longer tests still qualified and passed, with
24.7–106.9× speed. For integrated Pair128, 15 of 16 longer tests
qualified, and all 15 still passed, with 23.1–85.7× speed. The median
absolute change in speed ratio across the qualifying integrated tests,
including shorter diagnostics, was 0.4%. One earlier chat comparison
with the hybrid scorer crossed the target from 9.97× to 10.13×.
Treat numbers near a threshold with caution.

The experiment did not control core placement, clock speed or temperature.
Sampling cannot rule out every short-lived job between readings. Process
energy is the macOS estimate for the measured process and its threads,
including the interface to the timing harness. It excludes loading the
weights unless stated otherwise. It cannot measure power at the wall,
the rest of an application or carbon emissions. All measurements are
from one Apple M5 Max. These are native Rust observations and do not
measure a language binding or WebAssembly.

[Observed limits and hashes](../lab/cache/results/guard.json) ·
[Per-stage counts](../lab/cache/results/guard.csv) ·
[Stricter load check](../lab/cache/results/sensitivity.csv) ·
[Reproduction guide](../lab/cache/README.md)

## Would I release Light?

**Keep the Rust experiment separate and defer general publication.**
There is a reason for the estimator to exist. It gives a caller an
inexpensive number each time an agent adds a tool result, and can
preview many different continuations of one history. A service that
already maintains an exact Tocolo stream should usually keep it for
context limits. The [budget benchmark](agent-counting.md#do-fewer-budget-checks-actually-save-time)
shows how occasional full rechecks can absorb nearly all the saving.

* **One final prompt.** Use full Tocolo with a supported exact
  tokenizer. Include chat framing, tool definitions and provider
  overhead. Account for images and audio separately. These studies
  cover raw text only.
* **Long agent requests.** In [a comparison of 96 requests](agent-counting.md#what-does-one-long-request-cost-in-rust),
  Light saved roughly 0.17–2.10 ms per estimate versus regular
  Tocolo on the first traversal. Use it for previews where that
  difference matters. Across four profiles, 46 individual search
  estimates missed by more than 5%. The [default Tocolo sampler](agent-counting.md#first-traversal-with-an-initialized-counter)
  missed by that much four times.
* **Many candidate texts.** On the eighth draw's GPT-5.5 forum posts,
  replacing one million exact counts with Pair128 would save about
  **4.2 seconds of serial work and 23 joules** at the observed rates.
  One replacement saves about **4.2 microseconds**. These are
  extrapolations from an initialized counter on one Mac. For a pipeline
  that checks the finalists exactly, use the [filtering results](#what-if-the-application-still-needs-exact-answers)
  and count how often the estimate discards a useful item.
* **A growing request.** If the prefix is unchanged, start with its
  known count, or [estimate it once](agent-counting.md#what-if-the-first-count-is-missing).
  Keep a checkpoint and score every additional byte. This avoids
  repeatedly estimating the same long prefix. Use the same family
  throughout and rebuild after an edit.

I would offer one counter with two operations, a one-shot estimate
and a running update. Select the model family once. One universal
answer [cannot meet the target](#can-one-answer-serve-every-tokenizer)
across all tested families. Keep the sampling budget internal. A few
methods that won time on coding traffic [lost accuracy on search](agent-counting.md#can-we-cap-the-work-at-two-or-four-kib).

Before shipping, repeat the end-to-end comparison on an independent
CPU and an actual application. Check tokenizer versioning, weight
provenance and redistribution terms. One experimental pack holds
128 KiB of scores plus an eight-byte header. A real distribution
would need a way to select, verify and update the right pack. The
local package still includes the older Light tables and excludes
experimental packs.

Keep one Rust implementation. For a native binding, borrow suitable
buffers and consider batch calls. For a browser, measure conversion
and transfer separately. Copying and encoding the whole request on
every update can easily dominate scoring its last few bytes. A Rust
consumer has no WebAssembly dependency. Existing defaults and bindings
are unchanged.
