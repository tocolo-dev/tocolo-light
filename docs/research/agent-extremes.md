# Follow-ups on the largest estimation errors

The [first comparison](agent-first-pass.md) found that the most
severe misses with mix24 came from just two coding issues. We examined
where the estimator spent time and how much each error came from
sampling. The follow-ups use the prior test data for development.
Treat only the specified fresh cases as new evidence for each change.

## Wider spacing for medium requests

**A four-byte step reduced coding misses. On fresh coding histories,
first-pass time stayed within 1% of mix24.** For inputs from 32 KiB up to, but excluding, 128 KiB,
mix24 scores 4,096 byte pairs using two table lookups per score. One
uses the pair, the other the four-byte context beginning at that pair.
We tried spacing the scores four bytes apart. This keeps the lookups
and doubles the span. Reading a larger span still costs memory traffic.
Shorter requests and the long 24 KiB path stay unchanged.

We made the four original test sets development sets for this new
[study](../lab/agent/MEDIUM.md). It compares 37 layouts including
mix24, and checks each under eight placements including the original.
Eight finalists went into a [timing screen](../lab/agent/results/medium/screen/selection.csv)
against the original and mix24. **None met every target.** The
[four-byte choice](../lab/agent/medium_choice.json) improved the three
required coding measures, with 4.1% more time and 8.8% less estimated
energy than mix24. Median WAPE and p99 across the eight placements dropped by
8.7% and 6.5%. Our target was 10% for each. We froze this partial
win in `d3b08e0` before obtaining the next reference labels.

### How well did it transfer?

The next 1,024 SWE-smith issues and 512 search questions contributed
58,368 more paired counts using both formats and all 19 profiles.
They come from the same sources and can share content. The exact
encoders agreed with Tocolo. Direct scalar calculations reproduced
the medium Rust estimates, and scores outside this byte range were
identical to mix24.

| Changed range | Method | WAPE | p99 | Over 5% | Over 10% | Worst shortfall / excess in tokens |
|---|---|---:|---:|---:|---:|---:|
| Coding | Original | 1.98% | 6.50% | 1,379 | 12 | 3,472 / 7,304 |
| Coding | mix24 | 1.96% | 6.41% | 1,346 | 21 | 3,277 / 10,572 |
| Coding | Four-byte step | 1.81% | 5.89% | 791 | 20 | 3,391 / 9,894 |
| Search | Original | 2.06% | 7.51% | 80 | 0 | 2,363 / 2,865 |
| Search | mix24 | 1.97% | 6.59% | 60 | 0 | 2,407 / 2,505 |
| Search | Four-byte step | 1.74% | 6.21% | 63 | 0 | 2,410 / 2,103 |

Of the 30,761 affected coding comparisons, the new layout resolved
952 errors over 5% and introduced 397. The change in WAPE was −0.156
percentage points, with a 95% interval of −0.213 to −0.097 from
10,000 resamples of 816 affected issues. The largest positive error
fell, the largest negative error grew. The 1,235 affected search
comparisons span only **34 questions**. Both the WAPE and miss-rate
intervals include zero.

Across **all sizes**, coding WAPE moved from 1.88% to 1.79%. Errors
over 5% fell from 1,527 to 972, but errors over 10% went from 24 to
23, compared with 12 for the original. The largest coding error
remained 15,445 tokens. For search, one of the additional histories
had an error of 30,321 tokens, larger than any miss in the original
study. Its length put it outside the changed range. The observed
maximum depends heavily on what cases we happen to test.

[Development results](../lab/agent/results/medium/accuracy.csv) ·
[Fresh results](../lab/agent/results/medium/confirm/accuracy.csv) ·
[Paired changes](../lab/agent/results/medium/confirm/paired.csv)

### Did we pay for the larger span?

These are first-pass µs per call for 32 fresh histories per group
over four profiles and eight rotations. Percentage changes use medians
of paired ratios. They may differ from ratios of these displayed medians.

| Group | Original | mix24 | Four-byte step | Full Tocolo | Time vs mix24 | Estimated energy vs mix24 |
|---|---:|---:|---:|---:|---:|---:|
| Medium coding | 2.59 | 2.43 | 2.42 | 194 | −0.6% | −6.3% |
| Medium search | 7.37 | 3.06 | 3.99 | 256 | +32.8% | −4.3% |
| Search, no size filter | 13.54 | 7.31 | 7.29 | 557 | −0.7% | +6.7% |

I would keep the step as a coding experiment. On medium search, all
four profiles lost time against mix24 despite taking about 46% less
time than original Light. We cannot infer from these measurements
that an input classifier or another user-facing setting would help.

[Time and energy](../lab/agent/results/medium/confirm/times.csv) ·
[CPU checks](../lab/agent/results/medium/confirm/guard.csv)

## Can the tables learn unusual tool output?

**The average improved on fresh data. The worst percentage miss
got bigger.** Reading more text cannot fix every error. For some of
the original [large misses](../lab/agent/results/individual/diagnosis.csv),
the score assigned to a repeated pattern was wrong even when the
estimator saw every byte pair. We tried giving the fitter structural
examples without changing how estimates are computed.

The [plan](../lab/agent/SHAPES.md) kept the four-byte step, mix24
on long inputs, integer scoring and two 64 KiB tables. The new
[generator](../lab/agent/shape_fit.py) produced 4,948 punctuation
and whitespace patterns, 4,980 keyword and number combinations,
and 1,493 examples of aligned fields, escapes, URL encodings and
terminal colors. It removed exact overlaps with the earlier training
and evaluation inputs and the reserved data. Full Tocolo and a
second encoder agreed on all 216,999 training counts. For each of
19 profiles the zero-weight fit reproduced the previous pack byte
for byte. The estimator still does the same work at inference.

**Development.** We compared [14 training choices](../lab/agent/results/shapes/selection.csv)
on the six previous sets using just the four-byte schedule. We
[froze](../lab/agent/shape_choice.json) `all256` in `0314baf`.
This gives each generated example 1/16 weight. Among 118,142
comparisons the number outside 10% fell from 62 to 24, and pooled
WAPE from 1.47% to 1.43%. The mean absolute token error among
the worst 1% fell 6.9%, short of the 10% target. No candidate
met every target. The biggest undercount rose from 11,142 to
11,494 tokens. See [each panel](../lab/agent/results/shapes/accuracy.csv).

### Check on 928 more histories

We reserved the next 512 coding issues, 160 search questions and
256 multibyte questions before fitting. Both message formats were
counted on all 19 profiles. The exact counts agreed and both sets
of estimates matched independent scalar implementations. These
histories did not enter the rankings. The timing subset below uses
the first 32 histories from each group and only four profiles.

| Method | WAPE | p99 | Over 5% | Over 10% | Worst 1% mean, tokens | Largest miss, tokens | Largest miss, % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Light | 2.49% | 8.65% | 2,964 | 146 | 14,624 | 30,873 | 16.79% |
| mix24 | 1.53% | 5.99% | 843 | 29 | 7,476 | 19,969 | 15.28% |
| Four-byte step | 1.51% | 5.69% | 675 | 27 | 7,476 | 19,969 | 15.28% |
| Four-byte step with new tables | 1.44% | 5.52% | 609 | 22 | 6,906 | 18,345 | 15.88% |
| Sampled Tocolo | 1.06% | 5.06% | 367 | 13 | 6,147 | 11,898 | 13.09% |

[Fresh accuracy](../lab/agent/results/shapes/confirm/accuracy.csv) ·
[Paired differences](../lab/agent/results/shapes/confirm/paired.csv)

The last table change lowered WAPE by 0.069 percentage points
(95% interval of 0.055–0.085 points of improvement, from 10,000
resamples of whole histories). Of 35,264 comparisons, 149 moved
inside 5% and 83 moved out. The gains differ by workload.

* **Coding** had 491 misses over 5%, down from 554. WAPE went
  from 1.84% to 1.80%. The largest coding undercount grew from
  8,662 to 10,044 tokens. The same two issues still account for
  all 22 errors over 10%. The interval for the reduction in this
  rare event reaches zero. We cannot conclude it generalizes.
* **Multibyte search** improved from 1.43% to 1.32% WAPE, with
  94 misses over 5%, down from 102. There were 242 more
  undercounts of at least 512 tokens, up from 1,422 to 1,664.
* **Other search** had 24 misses over 5%, up from 19. WAPE moved
  from 1.28% to 1.27% and the interval includes zero change.

A low average still leaves risk concentrated in particular issues.
Of the 928 histories, 117 had at least one error over 5% across
profiles and formats with the new tables. That is a different
question from the miss rate for a single profile on one request.

### First pass on the new requests

The new weights cost **0.7% more time** at the median of 12
paired workload and profile ratios. Five were faster. Estimated
process energy was 3.3% lower. These differences are small for a
single host. The table below gives median first-pass µs per call
across the four profiles and energy for the new weights only.

| Group | Previous tables | New tables | Sampled Tocolo | Full Tocolo | New tables, µJ |
|---|---:|---:|---:|---:|---:|
| Coding | 2.88 | 2.84 | 183 | 197 | 9.6 |
| Search | 7.07 | 7.20 | 183 | 611 | 28.7 |
| Multibyte search | 6.67 | 6.73 | 427 | 1,769 | 32.1 |

Across the 12 comparisons the first-pass speedup ranged from
66.4× to 318.7× over full Tocolo and 23.1× to 74.7× over its
sampler. We kept 96 balanced rotations and discarded 20. Each
timing traversed 32 distinct strings. The 384 timed comparisons
had eight misses over 5% with the new tables and seven with the
old. Refer to the full comparison above for accuracy.

[Timings and matched errors](../lab/agent/results/shapes/confirm/times.csv) ·
[CPU checks](../lab/agent/results/shapes/confirm/guard.csv)

### Where the new tables still fail

These are post hoc checks. We kept the fitted tables and choice fixed.

* [Reading every pair](../lab/agent/results/shapes/confirm/diagnosis.csv)
  brought 404 of the 609 misses back inside 5%. All 22 misses
  over 10% still exceeded 5%, and 19 remained over 10%. On the
  [largest relative miss](../lab/agent/results/shapes/confirm/extremes.csv)
  the estimate was 4,193 tokens short of 26,412. A full scan using
  the same weights was still 3,965 short. A useful next target is
  how the scorer handles repeated sequences.
* Applying [seven hypothetical budgets](../lab/agent/results/shapes/confirm/budgets.csv)
  produced 246,848 decisions. Compared with the prior weights,
  false rejections fell from 469 to 433, and false admissions went
  from 363 to 364. An exact check within 5% of the budget left
  eight false admissions and 22 false rejections with the new tables.
  Use the exact tokenizer at a hard limit.
* The [earlier control sets](../lab/agent/results/shapes/confirm/controls.csv)
  isolate the weight change with the previous sampling rules.
  WAPE across 387,657 text comparisons moved only from 2.763%
  to 2.758%. WAPE for net additions to a known coding prefix
  rose from 0.942% to 0.975% across 8,398 comparisons. I would
  keep these weights specific to first-pass experiments.

## Checkpoint

The only library change is the [grouped Pair128 loop](agent-first-pass.md#faster-with-identical-counts).
The alternative sampling and table fits are local research candidates.
[Try the workers](../lab/agent/FIRST_PASS.md#try-the-local-rust-workers)
on a machine with the lab data. Two further copy experiments
passed [mix24 parity](../lab/agent/results/fill/parity.csv) and
[grouped parity](../lab/agent/results/one-buffer/parity.csv).
Timing was paused during the first screen after five of 96 rotations
when a competing build was detected. The second timing study has
not started. Neither has a speed result or changes the library.
