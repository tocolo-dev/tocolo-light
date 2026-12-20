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
