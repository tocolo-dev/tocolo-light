# Can the 128 KiB scorer improve without a bigger table?

The seventh draw showed a tendency to overestimate token totals on
multilingual passages. For longer inputs, time is also spent sampling
up to 16 KiB. Evaluate these two changes independently. Keep the
original Pair128 coefficients and sampling as the comparison point.

## Data

The [selection](balance_inputs.py) and [digests](balance_inputs.json)
were frozen at `996afe4` before evaluating the candidates. All previous
draws are now development data. Keep all evaluation text out of fitting.
Use only the eight calibration splits and the prior made from them.

There are 3,681 new raw strings. Screen for normalized duplicates and
shared fragments as in [draw seven](STANDALONE.md). Keep UltraChat
histories disjoint across all panels. The reserve of eligible OpenAssistant
trees was exhausted, so the request panel uses first messages from
additional UltraChat histories. The MLQA archive had no unused German
passages left after filtering. This draw cannot independently confirm
the earlier German result.

| Role | Panel | Texts | Source |
|---|---|---:|---|
| Primary | forum | 768 | Programming forum posts |
| Primary | articles | 361 | MLQA paragraphs in six languages |
| Primary | rust | 78 | Eight additional Rust crates |
| Primary | dialogues | 192 | Serialized complete UltraChat histories |
| Diagnostic | requests | 106 | User messages of 129–512 bytes |
| Diagnostic | sql | 640 | SQL examples serialized as compact JSON |
| Diagnostic | commands | 1,536 | 64 new command IDs in 24 languages |

All primary inputs exceed 512 bytes. The diagnostics include shorter
strings only. Prioritize long-text screening and report short failures.
Source overlap in topic and style remains possible.

## Decision

* Compute WAPE, signed bias, worst token errors and the share of inputs
  underestimated by more than 10% among those with at least 20 tokens.
  Use all 19 independent reference profiles and compare each exact label
  with pinned Tocolo. Bootstrap pooled WAPE and paired differences 4,000
  times by source ID, keeping translations together for commands.
* For the calibration change, require a decrease in both median absolute
  signed bias and mean WAPE across the 76 primary profile and workload
  combinations, weighting each combination equally. Require WAPE at most
  5% in each one. Allow at most 0.25 percentage points more underestimates
  beyond 10% across the primary panels combined. The goal is to improve
  calibration with identical runtime operations.
* For a smaller sampling budget, keep the original coefficients. Require
  the same accuracy and underestimation limits, and a reduction of at
  least 10% in median time per string relative to Pair128 on code and
  dialogues. Count each of the eight profile and workload comparisons
  equally. Report first-pass costs on the two smaller panels as well.
* Require at least 10× exact speed on all 16 primary timing comparisons.
  Use the [same timing protocol](PROTOCOL.md#what-counts-as-first-pass)
  with one full set of order rotations per panel and timed profile.
  Include setup separately, process energy, reuse and pressure passes.
  Check agreement with the independent integer replay on ordinary text.
  No fitting, threshold changes or candidate selection on the new draw.

## Fixed comparisons

Compare regular and default sampled Tocolo, UTF-8 bytes and Unicode scalar
counts divided by four (round up), Segmented, Compact, Pair128 and two
changes to Pair128. Nine rotations per workload and timed profile yield
252 trials. Test sampling and calibration separately. There is no combined
method in this comparison.

**Recentered** changes only the adjacent-byte scores. Keep the signed
four-byte table, the Rust loop and the sample budget identical. Use the
[fixed hashes](center_packs.json). Group the original calibration strings
by source, kind, language where available and byte band. Retain strata
of 16 or more examples and 4 KiB or more. This leaves 448 strata from
893,786 entries. Work with both alignments, whose combined target is
twice the token count minus one. For the log fit, use the geometric
mean of actual divided by predicted totals within a stratum, weighting
by the predicted count and flooring both at one. Fit a regularized
least-squares correction to those implied total differences. Round to
units of 1/64 token, allow at most eight units of movement per coefficient
and refine the highest impact entries by integer coordinate descent.

The [development screen](results/calibration_dev.csv) compared 33 recipes
on six profiles with 13 earlier workloads, on ordinary text over 512 bytes.
Choose `log-0.005`. It reduced mean WAPE from 3.07% to 2.84% and median
absolute bias from 1.96% to 1.33%. The lower penalty of 0.001 reached
2.79% and 1.13%, but the worst WAPE rose from 4.67% to 4.86% and large
underestimates on 513–4,096 byte examples rose from 25 to 35. Both log
variants increased short-text error. The goal here is a long-text tool.

**Half** uses the original table with 2, 4 or 8 KiB of payload in the
same 32-byte blocks. Thresholds stay at 32 KiB and 128 KiB of input.
Check the first sampling transition at 2,056 bytes. In a separate
[screen of 12 configurations](results/budgets_dev.csv) over the same 13
workloads and all 19 reference profiles, 2 KiB kept 246 of 247 passes
while reducing total payload from 7,255,151 to 4,536,983 bytes. At
1 KiB only 240 passed using the same blocks. At 2 KiB smaller 16-byte
blocks had slightly lower mean WAPE, but would change the inner loop.
Keep the shared loads and vary just one thing.
