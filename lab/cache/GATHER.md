# Can we overlap reads of scattered input?

The [first size study](SCALE.md) found that a shorter sample could
take **more** time on the first traversal. The half-budget loop on
64 KiB inputs was slower in all four profiles despite doing about
half as much arithmetic. This suggests testing the cost of bringing
sampled input into the CPU alongside the benefit of smaller tables.

## Keep the same answers

The [study worker](gather.py) copies the existing traversal into its
private build. Test [four ways](gather.rs) to process the very same
32-byte blocks with their six bytes of surrounding context. No CPU
intrinsics, operating-system hints or unsafe code. Each method handles
16 blocks at a time and uses the unchanged rounding and edge arithmetic.

1. **Stage** copies a group to the stack before running the regular
   loop on each member of the group.
2. **Lane** reads the same offset in each block before moving to the
   next offset. Store only references.
3. **Edges** loads both ends of each block first. Keep these words
   and references in the group and then process the remaining words.
4. **Queue** keeps a rolling buffer of 16 complete blocks. As one
   leaves the buffer the next takes its place.

Test each approach for both the original and half budgets. Before timing,
require identical per-string predictions across all size and natural
panels of the scale test, plus the synthetic boundaries and runs, for
each of the four timed profiles. Check each timed output against the
saved controls too. A change in accuracy is a defect.

## Compare costs

Use the same initialized pool and single calling thread as in the size
test. Include full regular Tocolo and both unchanged Pair128 policies
in the new build. Time first pass, second pass, after 64 MiB of reads
and in sustained reuse. Check estimated process energy and instructions.
Run 11 rotations on each of four profiles, seven panels and eleven
methods, giving 308 rotations total. Use the [same CPU checks](PROTOCOL.md)
and the 70 ms spacing between launches outside timers.

Use the **sparse** comparisons to select a method for replication. These
are the 256 and 512 KiB panels at both budgets, plus 64 and 128 KiB at
half budget. There are 24 comparisons. The initial observation concerns
these spacings, around 512 bytes or more between successive block starts.
A few trimmed UTF-8 slices may fall on the other side of a sampling
threshold. Group by requested size and budget as listed, without
reclassifying any inputs based on timings.

Require a median time saving of at least 15% over the matching unchanged
budget, faster results in at least 18 of the 24 comparisons, and no
increase in median estimated energy. Report medians of paired ratios.
Separately report effects on the 16 KiB panel, on 64 and 128 KiB at the
original budget, and on the eighth draw's Rust and dialogue panels.
A result that only works for sparse inputs warrants a separate test
with a size check. This is a performance study using prior data, with
no change to the model, the shipped defaults or the bindings.
