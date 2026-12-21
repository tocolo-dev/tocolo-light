# Spread the scoring work across medium-size requests

The 24 KiB choice improved long search histories. On the 512 SWE-smith
issues, 733 of 817 comparisons outside 5% were below 128 KiB.
[Scoring every pair](results/individual/diagnosis.csv) often helped.
It still missed 5% on all 25 severe errors concentrated in two issues.
This experiment targets coverage. Keep the weights and the previous
decision fixed. Treat those four evaluation sets as development data
for this new question.

## Scope and alternatives

Change only requests with 32,768 through 131,071 bytes. For all
other lengths return the frozen mix24 answer. Special cases for runs
always use the existing scorer. Compare these alternatives with the
same byte scores, integer rounding and endpoints as before.

* Spend 4,096 or 5,120 pair scores, with a four-byte adjustment at
  every position scored. Advance by two, four or six bytes. This
  covers a longer stretch of input for the same number of lookups.
* Score all pairs within 10,240 or 12,288 sampled bytes. Use twice
  every other correction or four times every fourth correction.
  This trades some context for broader coverage.
* Use eight or sixteen positions per window with ordinary or mirrored
  phases. Keep the original schedule. Assess sensitivity using the
  first eight shifts from [the position study](POSITIONS.md). Include
  the original layout in every comparison. No fitting.

Pool changed-length comparisons on the two coding sets for screening.
Keep changed-length search comparisons separate. Calculate WAPE,
absolute percentage p99, mean absolute token error in the worst 1%,
misses over 5% and 10% and the extremes in each direction. Give equal
weight to the geometric ratios of the first four metrics on coding,
using the actual results and median over shifts equally. Zero miss
counts get half a count added to both sides of a ratio. Select a
representative by lowest relative error for each of these eight
budgets. Break ties by name. This only limits the cost trial.

| Scores | Step in bytes | Adjustment |
|---:|---|---|
| 4,096 | 4 | all |
| 4,096 | 6 | all |
| 5,120 | 2 | all |
| 5,120 | 4 | all |
| 5,120 | 6 | all |
| 5,120 | 2 | every other or fourth |
| 6,144 | 2 | every other |
| 6,144 | 2 | every fourth |

## Speed test and decision

Use the previous 32 [coding histories](CHALLENGE.md) and the first
32 medium-size SWE-smith requests after issue 32 in the earlier
test, alternating JSON and plain by source index. Use four profiles.
Time the eight finalists, the original loop and mix24 with the same
[balanced launch and CPU checks](FIRST_PASS.md). Check that all Rust
estimates agree with direct arithmetic on development data. Preserve
all timing outcomes.

Require median time at most 1.05 times the original on each coding
group, and at most 1.15 times mix24 overall. Seek at least 10% lower
WAPE and p99, 20% fewer misses above 5% and no increase in the
worst 1% mean token error among medium coding comparisons, relative
to mix24, both on the real schedule and on the median of eight.
Allow up to 5% extra WAPE on the medium search group. Prefer methods
meeting all aims. Otherwise label it a miss, and check the best
speed-qualified option that improves WAPE, p99 and misses on coding
without exceeding the search allowance. If none do, keep mix24.
Rank within each tier by the same time, error and process energy
[preferences](TRADEOFF.md) relative to mix24. Use medians of paired
timing ratios, and the coding error ratios above.

## New cases

Use the next 1,024 eligible issues after the first 512 in the pinned
[SWE-smith order](SMITH.md) and the next 512 questions after the
previous 896 in [search order](RECHECK.md). Exclude additional training
overlaps before taking these new slices. Keep both representations,
and all 19 profiles. These are previously unmeasured tasks in the same
data sources. They can share owners and source code. Pin the lists
and winner before computing fresh reference counts or errors. Use
the same independent encoders and full Tocolo. Check complete and
medium-size requests separately. Report misses, extreme errors,
within-issue changes and uncertainty. Check that the many unchanged
large inputs cannot mask a medium-size regression.

If there is a speed-qualified challenger, compare the original,
mix24, the challenger and full Tocolo on the first 32 qualifying
medium coding histories, the first 32 medium search histories if
available, and the first 32 search histories without size filtering.
Alternate format by original index as before. Use eight balanced
rotations per group and profile. Report latency and estimated energy
as an independent check, without changing the choice. No public
mode or release decision follows automatically.
