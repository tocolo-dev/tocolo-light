# How much do we need to know about a new model?

**Token totals alone are useful.** On the [transfer texts](transfer.md),
learning from totals for 785,258 calibration strings got Balanced to
2.60% weighted error across 19 independently checked tokenizers. Adding
the exact locations of token starts took it to 2.09%. Picking a similar
tokenizer with just 512 count comparisons was much less reliable.

This is a validation experiment with local labels. No paid calls were
made. The Rust code, sampling budgets, storage and number of lookups
stay the same. The differences come from the tables.

## A controlled comparison

For each family we fitted two regressions using only totals. Each row
describes a string's byte contexts and the target is the count for the
whole string. The first fit produces Fast. We froze its rounded parameters
and fitted the [six-byte adjustment](six.md) to the remaining error.
The preview adds a prior estimate of how many tokens start in each byte
pair, wherever reliable token spans exist. The legacy Mistral tokenizer
has no usable aligned spans here. Both fits produced identical tables
for it.

We also selected 512 calibration strings between 32 and 256 bytes with
a fixed seed before looking at their counts. Each target had to borrow
tables from **other** verifiable families. One alternative takes the
single donor with the smallest sum of absolute count differences. Another
fits a nonnegative weighted combination of the donors' counts, with
greater weight on short strings. Offline we blend and round their lookup
tables once. Shared fingerprints remain unchanged.

| Balanced calibration | Transfer error | Worst family | Families ≤5% | [Mixed panel](panel.md) error |
| --- | ---: | ---: | ---: | ---: |
| Nearest donor, 512 strings | 5.71% | 11.89% | 7/19 | 8.28% |
| Weighted donors, 512 strings | 5.88% | 10.49% | 6/19 | 7.51% |
| V2 comparison | 4.72% | 5.78% | 13/19 | 4.06% |
| Fit from all totals | 2.60% | 3.17% | 19/19 | 2.82% |
| Preview with available starts | 2.09% | 2.46% | 19/19 | 2.22% |

Fast reached 3.32% from all totals and 3.02% with starts on transfer.
Each entry averages family-level weighted absolute errors equally.
The 24,642 transfer texts and 13,712 mixed texts were held out of
calibration. Both are now validation data.

There is an important limit on the 512-string experiment. It isolates
how to choose donor tables, given our existing infrastructure. The
underlying donors already use shared example weights based on counts
across the original profiles. Target-specific repeated-run rates and
the model resolver are still available. The experiment cannot establish
what a brand new model would cost to support from scratch.

## Agreement with estimates

Seven reference routes are themselves estimates. The table shows how
closely each method reproduces **pinned Tocolo estimates** on transfer.
Only independent measurements of the provider can establish provider
accuracy. Related routes can share the same source of error.

| Proxy family | V2 Balanced | Fast from totals | Balanced from totals | Blended Balanced |
| --- | ---: | ---: | ---: | ---: |
| Claude legacy | 4.31% | 3.03% | 2.33% | 6.51% |
| Claude modern | 3.12% | 2.07% | 1.47% | 10.39% |
| Gemma 3 route for Gemini | 4.51% | 3.31% | 2.55% | 2.25% |
| Gemini 4 | 4.69% | 3.30% | 2.51% | 2.33% |
| Grok | 3.76% | 3.87% | 3.14% | 2.42% |
| Grok early | 3.77% | 3.76% | 3.01% | 4.72% |
| Gemma 2 route for Gemini | 4.60% | 3.07% | 2.34% | 3.41% |
| Mean | 4.11% | 3.20% | 2.48% | 4.58% |

Simply borrowing the nearest family for Claude modern missed the
reference by 33.28%. A single prompt or a few English examples can
hide consequential multilingual differences. Keep uncertain routes out
of the two-mode preview and [check actual archived requests](recorded.md)
where available.

[Aggregate report](routes.json) · [Fit](../lab/route_fit.py) ·
[Scoring](../lab/route_report.py) · [Reproduce](../lab/README.md#fitting-from-totals)
