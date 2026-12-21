# Do the grouped reads help with actual agent histories?

[Grouping sampled blocks](../cache/GATHER.md) saved time for all four
implementations on a size sweep. The two strongest methods copied the
blocks in groups of 16 or fetched the ends of 16 blocks at once.
The first-pass gain was small or negative at some shorter spacings.
Repeat with `all4-1`, the unchanged variable budget and different data.
The objective is to return the *identical estimate*, including on runs
and unusual UTF-8 boundaries, with fewer stalls on a first traversal.
No change to streaming, sampling positions, weights or caller options.

## Inputs

Use the first 32 final requests in coding JSON, search JSON and the
second search panel with literal bodies. These were previously scored
for accuracy. They were never used to compare the four read orders.
For the length diagnostic use search JSON after position 32 in the
fixed order. For each of 48, 80, 112, 224, 320 and 448 KiB, select
the first 16 requests of at least that size. Remove the partial UTF-8
scalar at the right if necessary. Lengths can share the same underlying
request. These inputs measure performance. They give no independent
accuracy evidence.

Use the original four timed [size profiles](../cache/SCALE.md).
Require full Tocolo counts to match independent encoders. Reproduce
all natural reference counts and Pair128 estimates. Verify the
per-document outputs of every variant before measuring. Check cost
on the same histories and require those outputs on every timed run.
Keep full Tocolo, its two earlier sampling configurations, and the
byte-length heuristic as controls.

## Selection

Repeat all four original methods with the default sample size.
For the two leaders also try switching to grouped reads only when
the input length is at least twelve times the sample budget. This
is an average block spacing of 384 bytes, midway between the original
256 and 512 byte observations. The primary candidate is **gated
staging** because it reuses the entire existing scoring loop. The other
candidate is gated early reads of block ends. Only these two fixed
policies are eligible for integration.

Require the following for a change to the experimental counter.

1. For the 16 wide comparisons (112, 224, 320 and 448 KiB across
   four profiles), save at least 15% median time, win at least 12
   and have no median increase in estimated energy.
2. Across eight natural search comparisons, save at least 15% median
   time, win at least six and have no median increase in energy.
3. On the smaller 48 and 80 KiB sets together, and also on the natural
   coding panel separately, allow at most 5% median extra time or
   energy. No change in any answer is permitted.
4. Prefer gated staging when both pass unless gated early reads are
   more than 5% faster on the natural search panels. Retain the
   original if neither passes. Confirm any winner using the linked
   crate and check smaller texts before adopting it.

Use the [existing process and CPU checks](README.md#timing).
Time each of eleven methods in a fresh process, for eleven balanced
rotations per profile and input panel. Include the initial traversal,
the return after 64 MiB of unrelated reads and repeated calls. Rank
using per-profile median first-pass times and then medians of paired
fractions saved. Report secondary results at 10% background load
where at least three rotations meet that limit.

### Resolution of the length-only control

The initial run stopped at a zero elapsed interval after 31 complete
rotations and five load rejections. In a separate diagnostic on a
16-item panel, 112 of 256 length-only traversals took zero visible
clock ticks. All 256 traversals of each of the two candidate paths
and the reference Pair128 path had a positive measured duration.
Set aside the incomplete schedule. Repeat all 396 rotations from
scratch. Batch only the `bytes4` control 1,024 times for the first,
second, third and pressure measurements. Normalize its costs and
empty-command floor by the total item count. Mark it as throughput
only. Preserve single traversals for every estimator and all exact
counters. Keep the inputs, candidate selection, binary and host
checks unchanged.
