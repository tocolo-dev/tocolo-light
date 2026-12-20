# Can we count less text on the next set of issues?

The [first panel](issues.json) is development data from this point on.
The second is [fixed](confirm.json) at 128 new issues and the last eight
updates after at least 64 KiB of history. Do not change score tables,
thresholds or methods after scoring this panel. Use the same five profiles
and raw text boundaries. Preserve the first 32 issues for independent
first-pass timing in 11 rotations per profile and operation.

## Two possible improvements

1. **Adapt to the observed prefix.** Let A be its known count and E be
   the original Pair128 estimate on that same text. The unadjusted
   double-byte stream gives a rounded cumulative change D. Test
   `A + round(D × (E + min(A, 2E)) / (2E))`. This gives half the weight
   to an observed error and limits the influence of a bad prefix. Charge
   the estimate of the prefix to initialization. Require a single exact
   count before the first update. Do not reanchor later. The plain
   three-byte state remains the control. Also test initializing it with
   an estimate when no actual count is available.
2. **Sample a fixed amount of text.** Regularly spaced windows were
   deceptively good on agent logs. On synthetic records with alternating
   compressible text and dense identifiers, 32 centered windows of 64
   bytes gave 22.75% WAPE against the unthinned scorer. Moving each sample
   within its interval by successive multiples of the inverse golden
   ratio reduced this to 1.90%. These [stress tests](results/patterns.csv)
   compare two estimates. The [development screen](patterns.py) tests
   whether a repeated structure can fool the sampling policy.

For new requests compare 64 × 32, 128 × 32 and 128 × 64 bytes in the
interior (2, 4 and 8 KiB) with the integrated variable budget. Each uses
the [same scores](../cache/plain_packs.json). Retain the true edges.
Apply the original policy to short texts, non-ASCII first bytes and
possible runs. The replay starts with a JSON object. Keep 4 KiB as the
primary alternative because it is the smallest of these three budgets
to clear 5% on every development profile.

For updates with bias correction compare scanning the entire new message,
16 × 64 bytes (1 KiB), 64 × 32 bytes (2 KiB) and 128 × 32 bytes (4 KiB).
The 2 KiB cap is the primary time-saving alternative. The 1 KiB cap
had a larger tail on development. These samples apply to **complete
turns**. Splitting an addition can move the samples. Reserve streaming
claims for full coverage, which must survive arbitrary valid UTF-8 cuts.

## How to decide

For new requests require WAPE ≤5% and 10× speed over full Tocolo on every
timed profile. To recommend replacing the current sampler also require
at least 20% median time saved versus Pair128 and no increase in median
estimated energy. For updates apply the same absolute targets to errors
on new tokens and to speed over Tocolo streaming. To recommend an update
cap require 20% median time saved over the ordinary rolling loop and
fewer than 1% underestimates by more than 10% of the new tokens, pooled
once per distinct reference. Evaluate coverage of the raw request budget
separately. For the full-coverage adjustment require lower pooled update
WAPE, no increase in the number of such large undercounts and less than
10% median extra update time. Account for the prefix pass separately.

Keep the distinction between estimates and exact counts. Report every
candidate, including failures. These are CPU measurements on one Mac.
Use the [same baseline procedure](README.md#timing) and check all timed
counts against saved outputs. Validate the new kernels independently on
both panels before relying on them. A difference in stored IDs or full
reference counts requires investigation.
