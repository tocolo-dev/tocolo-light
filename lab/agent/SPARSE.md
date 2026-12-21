# Do fewer context lookups still work with the agent tables?

The [first experiment](RESIDUAL.md) used the original general-purpose
tables. Keeping three adjustments in four saved 10.5% of median update
time and 16.5% of estimated energy on the third coding panel. It was
faster on all five profiles. These are small gains near our 10%
threshold. Do not extrapolate that comparison to other scores or inputs.

## Transfer check

Use the frozen `all4-1` coefficients for all 19 profiles. Reuse the
[previously labelled panels](FEEDBACK.md), in compact JSON and literal
form. These are development data. Use a known prefix once, preserve
the position in the stream across turns and do not reanchor. Keep the
same complete additions and references used for `rolling` without
feedback. Measure WAPE on **new tokens**. Count shortfalls over 10%,
overestimates over 10%, undercounts of at least 512 tokens and their
intersection with the 10% shortfall rule. Report the worst shortfall.

Use the same private [Rust worker](sparse.rs) and verify the original
rolling predictions and every alternative against independent integer
sums. Keep the old schedule of corrections and all base scores unchanged.
The primary alternative `three` rounds 4/3 of the adjustment offline and
uses it in three positions out of four. Keep doubling one in two, tripling
one in four and quadrupling one in four as diagnostics. No new fitting.

To consider replacing rolling, require no new failures of the 5% WAPE
target on the 152 profile and workload pairs, no more than 0.10
percentage points increase in pooled WAPE on any of the eight workloads
and at most 0.25 points more undercounts above 10% on each. Also require
no additional undercounts above **both** the 10% and 512-token
thresholds. Check whether the 10% speed saving in the original run
survives excluding rotations above 10% background load. Require the same
timing criteria on the new scores in another guarded test before
recommending any change. Preserve the existing loop if transfer fails.
Do not change any public default.
