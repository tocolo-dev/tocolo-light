# Faster estimates for the first count of a long request

**Use grouped reads for the existing experimental Pair128 estimator.**
That change kept every tested estimate intact. On the two search
workloads the first count took 59% less time. Coding histories took
11% less time. This is the change in the Rust library.

**For a more accurate preview, the strongest tested tradeoff was
mix24.** This separate research candidate changes the scores and reads
more of longer inputs. It cut weighted error from 2.47% to 1.45%
and reduced errors over 10% from 233 to 25 in 59,774 comparisons.
On the timed subset it took about 2–8 µs per request. Full Tocolo
took hundreds of microseconds or more. For an application trying
many possible contexts, those differences can add up.

**Keep full Tocolo for decisions that require an exact count.**
Mix24 allowed more over-budget inputs than the old estimator.
Timing and accuracy improved much more consistently on search than
on coding. With a known prefix and a small new message, use the
[running counter](agent-counting.md). None of this changes a default,
a language binding or a published package.

The [latest follow-up](agent-extremes.md#check-on-928-more-histories)
tested a four-byte step plus new weights. It reached 1.44% weighted
error on a different set of 928 histories, compared with 1.53% for
mix24 on those same inputs. Its largest percentage error was higher.
This is a candidate for further testing on coding workloads.

* [How to read the numbers](#how-to-read-the-numbers)
* [Which changes preserve counts](#faster-with-identical-counts)
* [Errors on 1,573 held-back histories](#results-on-held-back-requests)
* [Speed against full and sampled Tocolo](#cost-on-the-same-inputs)
* [Timing each request individually](#one-request-at-a-time)
* [Context limits](#which-decisions-changed) and [appends](#appending-to-a-known-prefix)
* [How we chose the estimator](#what-moved-the-errors)
* [Follow-up experiments on the remaining misses](agent-extremes.md)

## How to read the numbers

Each estimate counts a complete text request, with no model-side
template, media, billing or hidden token allowance. Input length
and sample size are UTF-8 bytes. A scalar count divided by four
has to scan a Rust string. Its byte length is available directly.
Both divisions round up.

**Weighted error (WAPE)** is the sum of absolute errors divided by the
sum of reference token counts, as a percentage. Larger requests have
more influence. **p99** is a threshold on individual absolute percentage
errors. A **shortfall** means the estimate is too low. A **miss** here
means an absolute error strictly over 5% of the reference count.
Small weighted error can coexist with substantial individual misses.

All times come from one Apple M5 Max running macOS, with no core
affinity. First pass means one traversal of 32 distinct strings
per initialized Rust process on agent panels, divided by 32. It
excludes construction, loading text, language bridges and serialization.
The input is already in process memory. These timings cannot predict
the cost of a new command-line process per request. The byte-length
control uses 1,024 passes for clock resolution.

We required 30 seconds without an observed build or competing Tocolo
test, at most 15% CPU use for the final three seconds, then no such jobs
or more than 18% background load during the trial. The observer
samples roughly every quarter second. It can miss short bursts.
The energy figures are macOS estimates for the measured process,
including command handling. They are useful for comparing large
differences on this host. They do not measure wall power. All
Light paths use a single caller. Full Tocolo has a pool of four
threads available. Timings apply to Rust on this host. Other CPUs
and bindings remain unmeasured in this study.

The [reproduction guide](../lab/agent/FIRST_PASS.md) includes portable
checks of the committed tables. Local weights, complete texts,
tokenizer assets, per-request answers and timing traces stay in
the ignored working directory.

## Faster with identical counts

The first change is in the experimental [Pair128 loop](../src/v3/segmented.rs)
at `479f0eb`. Previously we read a block of input and looked up its scores
before fetching the next block. Now we read **16 blocks together**,
then score them. This gives the CPU more independent work while it waits
for scattered data. We can also use the high half of a multiplication to
locate each sample exactly. Each group uses a 576-byte stack buffer.
The method uses one caller, safe Rust and no heap allocation during counting.
The same 128 KiB of weights per profile produced
[27,911 matching counts and metadata records](../lab/agent/results/recheck/parity.csv)
including run, boundary and size controls.

The [first attempt](first-pass.md#can-we-reduce-the-cost-of-fetching-the-samples)
missed its energy requirement. Even two identical implementations showed
[a launch-order effect](../lab/agent/PLACEBO.md). We left that result as
recorded. We then [specified a new test](../lab/agent/RECHECK.md) with
time and accuracy first, a flag for energy increases above 10%, and equal
weight for each launch order. Here are the median changes relative to
the old loop. **Negative means lower cost.** A win is one workload and
profile with a lower first-pass time.

| Input | Time | Wins | CPU cycles | Estimated process energy | Time after 64 MiB of reads | Repeated time |
|---|---:|---:|---:|---:|---:|---:|
| 256 B and 4 KiB | −0.8% | 4/8 | +0.3% | +3.8% | −0.8% | −0.1% |
| 16, 48, 56 and 64 KiB | −7.1% | 16/16 | −6.6% | +3.3% | −5.9% | −11.7% |
| 72, 88, 104, 224 and 288 KiB | −53.3% | 20/20 | −48.7% | −17.9% | −53.1% | −35.5% |
| Coding | −11.2% | 4/4 | −12.2% | +0.8% | −12.1% | −9.3% |
| Search | −59.0% | 8/8 | −57.9% | −24.3% | −58.9% | −33.0% |

[Summary](../lab/agent/results/recheck/summary.csv) ·
[Launch orders](../lab/agent/results/recheck/cost.csv) ·
[Absolute costs](../lab/agent/results/recheck/times.csv) ·
[CPU checks](../lab/agent/results/recheck/guard.csv)

The four slower cases all used the unchanged short path. The largest
increase was 1.34%. On sampled text the instruction count **rose** about
3.2%. The cycle savings are consistent with hiding memory latency.
The test did not measure cache misses directly. Pooling launches instead
of adjusting for order gave 6.4% time saved on coding and 58.8% on search.
On coding the energy change shifts from +0.8% to −5.0% depending on that
choice. The small energy differences provide weak evidence.

In a [separate run with individual timers](../lab/agent/results/recheck/individual.csv)
we inserted 32 MiB of unrelated reads before every call. Median search
time fell from 23.0 to 8.4 µs, and coding from 2.67 to 2.46 µs.
Across eight rotations, 255 of 256 search comparisons and 108 of 128
coding comparisons had lower medians. Without those reads the respective
win counts were 254 and 108. The latency figures here are medians of
the workload/profile medians over all calls. The last
[individual test](#one-request-at-a-time) uses per-request medians first.

## Results on held-back requests

These were the first measurements after freezing [mix24](../lab/agent/recheck_choice.json).
We kept 512 ordinary [search questions](../lab/agent/RECHECK.md),
37 remaining coding issues, 512 tool histories from
[SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories)
and a separate 512-question [multibyte search set](../lab/agent/NONASCII.md).
That last set requires at least 40% non-ASCII bytes in JSON. The
SWE-smith issues came from 98 repository owners absent from the earlier
coding sets. Shared dependencies and public source text can still
correlate examples.

We counted each of the 1,573 histories as JSON and as literal text
across 19 profiles. Full Tocolo agreed with independent encoders on
all 59,774 counts. These are 38 correlated comparisons per history.
The four sets have different sizes. The large change on multibyte text
has a strong influence on the pooled result.

| Source | WAPE, old → mix24 | p99, old → mix24 | Misses over 5%, old → mix24 | Worst 1% mean absolute tokens, old → mix24 |
|---|---:|---:|---:|---:|
| Search | 1.67 → 1.35% | 5.45 → 4.38% | 344 → 95 | 7,087 → 5,568 |
| 37 coding issues | 1.62 → 1.64% | 4.51 → 4.90% | 6 → 12 | 1,522 → 1,613 |
| SWE-smith | 2.00 → 1.93% | 6.41 → 6.55% | 847 → 817 | 6,255 → 6,008 |
| Multibyte search | 3.21 → 1.39% | 10.04 → 5.15% | 4,238 → 228 | 19,247 → 9,586 |

[All methods](../lab/agent/results/packet/final/accuracy.csv) ·
[By profile and format](../lab/agent/results/packet/final/profiles.csv) ·
[Paired intervals](../lab/agent/results/packet/final/intervals.csv)

Pooled WAPE was 2.47% for the original, **1.45% for mix24**,
1.10% for sampled Tocolo, 17.58% for UTF-8 bytes divided by four and
33.94% for Unicode scalars divided by four. The 95% intervals for
the change in WAPE were −0.41 to −0.25 percentage points for search
and −1.95 to −1.69 for multibyte search. Both coding intervals
included zero. The bootstrap resampled whole issues or questions,
10,000 times within each set. Development targets for search did
not all recur on the new data. Ordinary search WAPE and p99
declined about 19.4% and 19.6%, just short of 20%.

### Are the worst errors on the same requests?

The [paired comparisons](../lab/agent/results/individual/transitions.csv)
show 4,648 earlier misses over 5% resolved and 365 introduced. Another
787 stayed outside 5%. Across the four panels 214 histories had at
least one miss, down from 610. On 37,663 comparisons absolute error
declined, 64 tied and 22,047 got worse.

We took the [worst 1% by absolute tokens](../lab/agent/results/individual/tails.csv)
in each panel. Of those 600 old misses, 517 got smaller. Their mean
fell from 10,630 to 4,662 tokens. Selecting instead by the **new**
worst 1% gives 6,907 tokens before and 6,918 after. Choosing either
tail favors the other method. The first table compares each method's
own tail.

| Biggest single error | Original | mix24 |
|---|---:|---:|
| Overestimate in tokens | 36,578 | 19,051 |
| Underestimate in tokens | 13,780 | 10,626 |
| Overestimate in percent | 15.18% | 14.53% |
| Underestimate in percent | 13.52% | 12.04% |
| Comparisons over 10% | 233 | 25 |
| Underestimates of at least 512 tokens | 10,961 | 12,926 |

These maxima can involve different requests. A post hoc
[error analysis](../lab/agent/results/individual/diagnosis.csv)
recalculated the same weights using every pair on the 1,152 new
misses. This brought 975 inside 5%. **All 25 misses over 10% came
from two SWE-smith issues.** Reading all pairs left all 25 outside
5%, with 14 still beyond 10%. For example, the [largest relative
overestimate](../lab/agent/results/individual/extremes.csv) added
15,129 tokens to a true count of 104,117. The full scan still added
12,784. Additional sampling alone cannot resolve those cases.
This diagnostic examines selected errors. It cannot show whether
full scanning would have created other misses.

## Cost on the same inputs

We compared the first 32 histories in each set on GPT-5.5, Gemma 4,
Llama 4 and Qwen 4. JSON and literal messages alternate. Both
full counters reproduced every reference length. This smaller timed
sample has 512 comparisons, **1.39% pooled WAPE** and six individual
misses above 5%. For each of the 16 profile/workload combinations
mix24 met the goal of at least 10× the speed of full Tocolo and
at most 5% WAPE. The speed advantage ranged from 56.6× to 304×.
These are median first-pass costs for batches of distinct requests. The next section checks single calls.

Each cell is a median over four profile medians, in **µs per request**.
The old and grouped columns use identical weights. Mix24 uses the new
weights. Using the stored byte length costs roughly 0.001 µs throughout.

| Task | Median bytes | Old | Grouped | mix24 | Characters ÷ 4 | Tocolo sampled | Tocolo full | HF Tokenizers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Search | 270,195 | 13.80 | 5.77 | 7.71 | 10.68 | 166 | 531 | 3,407 |
| Coding | 64,826 | 2.50 | 2.28 | 2.20 | 2.66 | 196 | 194 | 843 |
| SWE-smith | 86,988 | 3.82 | 2.75 | 3.59 | 4.74 | 171 | 213 | 1,522 |
| Multibyte search | 301,060 | 13.01 | 5.29 | 6.80 | 10.87 | 436 | 1,737 | 3,667 |

[Per-profile speeds](../lab/agent/results/head_cost/summary.csv) ·
[All costs](../lab/agent/results/head_cost/times.csv) ·
[Lengths](../lab/agent/results/head_cost/inputs.csv) ·
[Matched accuracy](../lab/agent/results/head_cost/accuracy.csv) ·
[Timing guard](../lab/agent/results/head_cost/guard.csv)

* **Rust counting.** In all 16 cells mix24 took less time than the
  original Light or counting Unicode scalar values. It beat the faster
  grouped loop in just two. On already-warm repeated passes the
  original Light won 12 cells. With 64 MiB of intervening reads,
  mix24 won all 16 vs the original. Limiting the data to cells with
  three or more trials at ≤10% background retained 10 cells. All 10
  beat the original on first pass.
* **Full counters.** We tested pinned full Tocolo 2.1 and Hugging Face
  Tokenizers 1.0.0. Tokenizers writes token IDs into a reusable buffer.
  Both Tocolo libraries only return counts. Timings exclude setup and
  include the first use of an initialized counter. We used no special
  tokens, padding or truncation. These numbers describe these
  [specific workers](../lab/agent/HEAD_TO_HEAD.md).
* **Sampled Tocolo.** On coding, every profile took the exact path on
  all 32 requests. The counts on SWE-smith, search and multibyte
  search were 24, zero and one per profile. The mix24 first pass was
  19.3–94.3× as fast as this sampler across the 16 comparisons.
* **Energy.** In the same order as the table, median mix24 estimates
  were 26.8, 7.3, 12.2 and 33.5 µJ per request. Full Tocolo was
  7.60, 1.08, 1.77 and 31.55 mJ. Relative to original Light the
  median increase across the 16 paired comparisons was 22%. A
  product that mostly sees warm data or runs on a battery has a
  reason to favor the cheaper grouped variant.
* **Startup.** The research worker spent roughly 45–50 µs loading
  one local Light pack. A fresh worker per prompt would spend
  several times as long on that alone as it spends on the estimate.
  Keep the borrowed table alive across calls.

## One request at a time

We then timed **each call separately**. Each number is the median of
the four profile medians across 32 requests, after taking the median
of six measurements for each request. The p95 uses the 95th percentile
of those 32 request times per profile. It describes how much the inputs
differ on this host. It cannot predict the production p95 of an application.

| Task | Old µs | Grouped µs | mix24 µs | mix24 p95 µs | mix24 µs after 32 MiB | Within 5% and ≥10× faster than full, old → mix24 |
|---|---:|---:|---:|---:|---:|---:|
| Search | 14.26 | 5.75 | 7.17 | 10.91 | 7.06 | 126 → 127 of 128 |
| Coding | 2.24 | 2.19 | 2.16 | 2.61 | 2.38 | 127 → 125 of 128 |
| SWE-smith | 2.47 | 2.24 | 2.21 | 8.16 | 2.36 | 122 → 126 of 128 |
| Multibyte search | 14.27 | 5.39 | 6.60 | 10.61 | 6.73 | 113 → 128 of 128 |

In both settings **all 512** request and profile pairs were at least
10× faster than full Tocolo with each of the three Light implementations.
The accuracy requirement reduced that to **506 with mix24** and
488 with the other two. Six misses among 512 comparisons on this
subset is a lower rate than 1,152 among 59,774 on the full set.

Relative to the original, grouped reads made 468 of 512 requests
faster without changing their counts. Mix24 was faster on 435,
with equal or smaller errors on 260 of those. It was faster than
grouped reads on just 115. With 32 MiB of unrelated reads **before
each timed call**, this last figure rose to 300. The [192 balanced
rotations](../lab/agent/results/individual/guard.csv) used the same
profiles, inputs and [workers](../lab/agent/INDIVIDUAL.md).
Ten more rotations were discarded. The [per-profile table](../lab/agent/results/individual/times.csv)
also includes paired speed ratios against sampled Tocolo.

## Which decisions changed?

These checks use seven hypothetical raw-text budgets from 8,192 to
524,288 tokens. They reuse the same comparisons at different limits.
The 418,418 decisions are repeated scenarios on the same
requests. Of these, just 17,265 were within 10% of the true boundary.
No input was that close to 524,288.

| Estimator | Admitted over budget | Rejected a fit | Rechecked within 5% | Still admitted over budget | Still rejected a fit |
|---|---:|---:|---:|---:|---:|
| Original Light | 451 | 1,469 | 8,361 | 8 | 128 |
| mix24 | 488 | 857 | 8,454 | 6 | 20 |
| Sampled Tocolo | 386 | 352 | 8,513 | 1 | 7 |
| Bytes ÷ 4 | 16,239 | 84 | 9,386 | 11,741 | 18 |
| Characters ÷ 4 | 32,170 | 74 | 9,234 | 27,657 | 18 |

Before rechecking, mix24 let through **37 more** over-budget cases.
All 488 fell in the subset near the boundary. Checking every estimate
within 5% of the budget with the exact counter reduced wrong decisions
from 1,345 to 26. Two residual false admissions were at 16,384,
and four at 32,768. This is an illustration for a soft limit.
[Counts by budget](../lab/agent/results/limits/budgets.csv) and
[risks by source](../lab/agent/results/limits/risks.csv) cannot
guarantee no overflow on future inputs. Use exact counts at hard limits.

## Appending to a known prefix

We checked eight updates on the same 128 histories and four profiles,
verifying **4,608** complete prefix counts. Only the weights changed
inside the rolling estimator. The extra sample locations used for a
first count do not affect these measurements.

| Error measure | Previous weights | New weights |
|---|---:|---:|
| Final request, including the known prefix | 0.29% | 0.19% |
| Net growth across eight updates | 1.83% | 1.21% |
| Individual additions, 4,096 comparisons | 2.36% | 1.87% |

The pooled improvement came from multibyte search. On individual
additions, WAPE there fell from 3.10% to 1.76%. On ordinary search,
coding and SWE-smith it rose from 2.03%, 1.35% and 1.97% to 2.05%,
1.46% and 2.08%. For SWE-smith the worst single shortfall went from
152 to 303 tokens. Keep the [existing append path](agent-counting.md)
separate from the first-pass experiment. See [all growth errors](../lab/agent/results/growth/errors.csv).
A known prefix makes an error expressed relative to the whole
request look especially small.

## What moved the errors

An estimation error can come from the score assigned to the bytes
or the choice of which bytes to read. We separated these by scoring
each long text exhaustively with the same tables. Even if we read
every pair, the original weights overestimated the earlier search
set by about 2.7% in aggregate. Sampling more bytes could only address
part of the problem.

We kept the existing 130,706 supervised examples, then
added 3,982 abstract and reading passages and 8,004 distinct
[DuReader Robust training passages](https://huggingface.co/datasets/PaddlePaddle/dureader_robust)
plus 1,000 groups of eight. These additions helped on the earlier
multibyte search data. They barely changed accuracy on a new,
mostly ASCII set. A very large positive miss there was sensitive to
whether line breaks were escaped. We trained on 6,912 generated
separator patterns covering all ASCII punctuation. We then added
15,688 distinct [SQuAD training contexts](https://huggingface.co/datasets/rajpurkar/squad)
to improve the ordinary-text bias. Adding question and link variants
of those passages gave mixed results. The selected passage recipe
uses zero weight on those variants. Every new training count was
checked against full Tocolo. None of the search tests or coding test
cases supplied training examples.

The original large-input budget covers 512 windows of
32 bytes. We tested shorter windows at more locations, grouping reads
and precomputing fractional positions. The 24 KiB variant covers 1,536
16-byte windows on long inputs. The 32 KiB variant covers 2,048 and
reflects the offset in every other interval. For example, sampling near the start
of one interval means sampling near the end of its partner. Each
window includes a little additional context for scoring. The stated
budget counts payload bytes only. Actual memory traffic is higher.
The full variants halve or quarter the budget on smaller inputs.
The size-dependent variants keep the previous window count and
width below 128 KiB.

### Validation only

These rows use the same 256 questions, two text representations and
19 profiles. That makes 9,728 comparisons, with correlated results for
each question. The error review guided subsequent experiments. Use
the [locked results](#results-on-held-back-requests) for assessing
transfer to other inputs.

| Change | Weighted error | 99th percentile | Over 5% low / high | Largest shortfall / excess, tokens |
|---|---:|---:|---:|---:|
| Original or grouped reads alone | 1.61% | 5.41% | 9 / 166 | 7,745 / 23,677 |
| Extra reading passages, original sampler | 1.62% | 5.47% | 4 / 171 | 7,574 / 23,390 |
| Same fit with 24 KiB | 1.41% | 4.64% | 0 / 49 | 6,317 / 22,676 |
| Add synthetic separators at 24 KiB | 1.37% | 4.48% | 0 / 28 | 6,722 / 10,034 |
| Add SQuAD passages at 24 KiB | 1.27% | 4.09% | 1 / 3 | 6,882 / 10,093 |
| Same passage fit at 32 KiB | 1.17% | 4.03% | 5 / 3 | 5,435 / 10,462 |
| Same fit at 32 KiB, every other correction | 1.23% | 4.23% | 7 / 11 | 6,550 / 10,477 |

[Baseline and windows](../lab/agent/results/packet/validation/accuracy.csv)
· [Separator training](../lab/agent/results/structure/accuracy.csv)
· [Passage training](../lab/agent/results/passages/accuracy.csv)
· [Configurations](../lab/agent/results/challenge/accuracy.csv)

**Four misses was an unusually good draw.** We tried 16 preassigned
variations of the sampling positions on the same validation requests.
At 24 KiB, the number of misses over 5% ranged from 4 to 61 with a
median of 35. At 32 KiB it ranged from 2 to 30 with a median of 14.5.
The old estimator had a median of 207.5. We kept the original position
generator. These are [sensitivity ranges](../lab/agent/results/positions/summary.csv)
on repeated data. They do not predict the worst possible error.

**Undercounts matter.** Reducing positive bias improved the largest
errors but increased the frequency of shortfalls of at least 512
tokens. There were 1,978 of these for the old estimate, 2,827 at
24 KiB and 2,507 at 32 KiB. Each threshold answers a different
question. An error of 512 is 5% of 10,240 tokens and only 0.5% of
102,400 tokens.

### Which alternatives did we rule out?

* [Penalizing window-to-window variation](../lab/agent/results/variance/accuracy.csv)
  cut sampling noise. At high strengths the full scan also developed
  a sizable negative bias. At the largest strength, the 24 KiB version
  reached 3.42% weighted error on validation and 1,853 shortfalls
  beyond 5%.
* [One lookup per byte pair](../lab/agent/results/one/accuracy.csv)
  looked good on earlier multilingual histories. Its best validation
  error at 24 KiB using 16-byte windows was 1.68%. The second lookup
  helps distinguish contexts with the same two starting bytes.
* [Using one correction for two pairs](../lab/agent/results/alternate/accuracy.csv)
  reduces four table lookups to three. Applying twice the correction
  to the first pair costs accuracy if the next pair differs.
  [Shrinking the corrections](../lab/agent/results/corrections/accuracy.csv)
  gave small, inconsistent gains across workloads.
* [Checks on earlier collections](../lab/agent/results/retention/controls.csv)
  found that the new passage fit improved five of six one-shot text
  sets with the old sampler. Source-code weighted error went from
  2.13% to 2.19%. When appending to a known coding prefix, the
  largest shortfall across the four earlier sets grew from 954 to
  1,350 tokens. New first-pass weights are not automatically better
  for updates.

### Why 24 KiB on larger requests?

We compared 14 [sample layouts](../lab/agent/results/packet/summary.csv)
and then 14 [complete estimators](../lab/agent/results/challenge/selection.csv).
Treat timings from each screen separately. Each method occupied
each launch position once. Only two complete estimators passed
[all criteria](../lab/agent/TRADEOFF.md). Both increase the sampling
budget only at 128 KiB. All 32 coding histories in the timing screen
fell below this boundary and 60 of 64 search histories reached it.

| Finalist | Search µs | Coding µs | Validation WAPE | Validation p99 | Misses over 5% | Worst 1% mean, tokens |
|---|---:|---:|---:|---:|---:|---:|
| Original | 14.69 | 2.77 | 1.61% | 5.41% | 175 | 8,177 |
| Grouped reads | 6.11 | 2.47 | 1.61% | 5.41% | 175 | 8,177 |
| Grouped with new weights | 6.24 | 2.43 | 1.45% | 4.90% | 82 | 6,327 |
| **24 KiB from 128 KiB** | **8.04** | **2.45** | **1.28%** | **4.23%** | **23** | **5,303** |
| 32 KiB from 128 KiB | 10.22 | 2.49 | 1.19% | 4.27% | 27 | 4,812 |

The original aims required at least 15% less time on search and at
most 5% extra time on coding, a reduction of at least 20% in both
WAPE and p99 on each search set, and a lower mean absolute token
error among the worst 1% on each. The new weights alone had the
best combined score but missed the validation accuracy targets.
The two qualified methods scored 0.799 and 0.864 relative to the old
estimator. Lower is better. I assigned time and accuracy 37.5% each
and estimated energy 25% in a geometric mean. Removing energy entirely
kept the same winner among qualifying methods.

We [froze the choice](../lab/agent/recheck_choice.json) in `df71b95`.
It uses `t16p10` weights throughout, and switches to 1,536 windows
in groups of 32 at 131,072 bytes. In this screen that saved 44.8%
of search time and 11.9% of coding time vs the original, with
**30.8% and 1.9% more estimated energy**. Relative to the faster
grouped loop it spent 32.0% extra time on search. On the
[smaller coding examples](../lab/agent/results/challenge/accuracy.csv)
outside the timing screen, p99 went from 5.47% to 5.85%.
