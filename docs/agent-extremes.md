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
