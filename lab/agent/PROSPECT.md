# One pair of tables for both message formats

## What changed offline?

The [earlier screen](LANGUAGE.md) missed the 5% target on one of the
20 new collection and profile pairs. In addition, the mean signed
error on literal tool updates was +1.78%, versus +0.07% on compact
JSON. A caller should not have to pick a different estimator for one
serialization.

Use only the 1,166 earlier calibration issues for fitting. Re-render
their 14,173 additions [with literal bodies](literal_inputs.json) and
count them independently again. Add the resulting 33,863,088 bytes to
the prior design. Keep both representations. In a control run before
adding the literal inputs, verify the original loss still reproduces
the prior set of scores byte for byte.

For each input let N be the greater of 512 and its byte length, and
let T be the greater of 128 and the mean number of reference tokens
across all five profiles. Put R = N / (4 T), clipped to [0.25, 4].
The prior loss weighted each squared error by 1/N. Test six [weighting
choices](literal_weight.rs) with regularization 1, 4 and 16. R/N
deemphasizes examples with unusually many tokens for their size.
R²/N approximates byte-weighted squared relative error.

The [first 18 variants](results/literal_summary.csv) cut the error
on literal updates. With the R² fit at penalty 4 the worst collection
and profile was still 5.17%. Increasing the power of R or emphasizing
the joined examples in [18 more fits](results/density_summary.csv)
brought it to 5.05% at best while increasing large percentage misses.
All comparison data in these screens now count as development data.

### Natural paragraphs

The prior calibration used only the first 240 bytes of each WiLI
training paragraph, trimmed at a UTF-8 boundary. For each language,
[restore full paragraphs](natural_fit.py) whose original prefix and
language exactly match the retained training split. Use up to 96 by
hash order from the eligible 513 through 65,536 byte training texts.
Exclude duplicates with the earlier collections. Use only the train
members of the archive. Combine short groups from the original
calibration split in order, verifying the individual strings against
the original packed windows. No label from a test issue, passage or
development screen is included in the fits.

The new 25,173 documents include 19,001 complete training paragraphs,
covering 233 languages. All 125,865 counts agreed with full Tocolo.
[Compare 18 more fits](results/natural_summary.csv) on seven sets
of coding issues, one literal rendering of the seventh set and seven
other collections. Across the non-agent sets there are 49,119 texts
and 196,476 comparisons in the four-profile pool. There are 45,056
comparisons of compact JSON growth and 8,192 of literal growth.
All five profiles contribute to the worst profile column.

| Development candidate | JSON growth | Literal growth | Worst other profile | Other under by >10% | Other severe | Largest JSON shortfall |
|---|---:|---:|---:|---:|---:|---:|
| Earlier mixed table | 1.34% | 2.38% | 5.34% | 2,932 | 6 | 1,428 |
| Literal training, R², penalty 4 | 1.31% | 1.37% | 5.17% | 3,019 | 6 | 1,286 |
| Natural, R², penalty 1 | 1.26% | 1.33% | 4.80% | 2,700 | 3 | 1,286 |
| Natural, R³, penalty 1 | 1.27% | 1.33% | 4.74% | 2,777 | 2 | 1,162 |
| **Natural, R⁴, penalty 1** | **1.28%** | **1.33%** | **4.69%** | **2,866** | **2** | **1,145** |
| Natural, R⁵, penalty 4 | 1.35% | 1.38% | 4.64% | 2,987 | 2 | 1,325 |

Freeze the highlighted `all4-1` fit. Limit its multiplier R⁴ to
[1/16, 12] before dividing by N. All fits retain the same 128 KiB of
scores, arithmetic, integer ranges, order of input reads and 64-byte
stream state. Larger exponents bought little in worst-case WAPE and
increased large percentage shortfalls. The choice also has a cost.
The R² variant had slightly lower JSON growth error and fewer large
percentage misses on other text. None is a safe bound. The selected
table still has four severe JSON misses and a final sampled total
under by 12,925 tokens on one long request.

## Prospective checks

Use [a new selection](prospect_cases.json) of 128 issues from the
last raw shard. Exclude all 896 previous test and 1,166 calibration
issue IDs. Exclude exact training duplicates in either message format.
The first input-only selection stopped before labeling. Too few
independent issues still had at least 64 KiB before eight more updates.
Keep all 59 remaining eligible issues at that size. Fill the cohort to
128 with 69 of 106 issues starting at 32 through just under 64 KiB. Within each
stratum order by the hash of `Light-prospect/` plus issue ID. Report
both strata separately and together. The timed 32 still come only from
the longer group. Score compact JSON and literal messages as two
renderings of the same issues.

Keep the [previous evaluation](LANGUAGE.md) and its five references,
10,000 paired issue resamples, full Tocolo and Tokenizers controls.
Compare the original, tool, mixed and selected scores, with 64-piece
split checks and independent integer calculations for the selected
one. Call the selected methods `dual_*` here. Use their weights
for fixed caps. In both formats require at least 25% lower growth
WAPE than the original with a paired interval excluding zero,
at most 0.25 percentage points more growth or final one-shot WAPE
than the previous mixed fit, WAPE below 5% on each profile for
both tasks and undercounts over 10% on fewer than 1% of additions.
Specifically test whether literal growth error is below 2%.
Report large misses and the budget checks even on a pass.

Check another six historical collections separately. Include longer
passages in the three older multilingual reading sets, Python and
Rust files, scientific text and tool prompts and schemas, and mixed
multilingual and dialogue inputs. Omit SWE examples from the practical
suite to reduce the chance of common issues. Use all unique inputs
over 512 bytes, rejecting exact duplicates from the calibration
sets, the preceding seven domain tests and earlier members of
this comparison. Check each archived reference against a fresh
independent count and full Tocolo. Include all five profiles and
report the planned pool of four alongside the all-five calculation.
Test for <5% per profile and collection and no increase above
0.25 percentage points in pooled error versus original. Do not
treat these archival comparisons as entirely new benchmarks for
the whole project.

For timing prioritize the actual selected table. Time the first 32
compact-JSON histories on the new panel, 256 updates in order and
32 final samples per rotation, with the [original timing guard](README.md#timing).
Use 11 rotations per profile and operation, 70 ms between counters
and a new process per method. Measure first traversal with an
initialized counter. Keep setup, prefix and update costs visible.
Check every timed count. Require the same profile and timed subset
to clear **10× speed and ≤5% WAPE** versus regular Tocolo on a
full request and versus the exact stream for additions. Include the
cost of getting an exact prefix when it was unavailable. Never count
an externally supplied prefix as a time saving in that case.
