# Should Pair128 gather every sampled block in groups of 16?

The two size switches failed their [replication](ARRIVAL.md).
We did not advance either to its [planned test](LINKED_READS.md).
Copying groups of 16 whenever sampling was active looked better on
actual agent requests and on 80 KiB text. Treat those measurements
as development evidence for this single new candidate. No further
search over spacing, block size, group size or thresholds.

## One implementation

Change only how the experimental Pair128 implementation fetches
sampled blocks. Copy the 16 blocks to a small stack buffer before
running the existing inner loop on them in order. Do this whenever
Pair128 samples. Preserve the sampler, full-coverage path, run
detection, pack layout and API. Use only safe portable Rust. Link
the proposed Rust library directly alongside the earlier code at
`b5f41befe0d8e301f8a27d026a8d1f3e41d4eaa0`. Use the existing caller
and the same `all4-1` packs for both. Check both counts and metadata
under **all 19** profiles. Confirm the natural counts against the
saved agent answers. Use an independent scalar unit test on either
side of the actual sample and budget boundaries.

## Inputs

Use the as yet untimed histories from `LINKED_READS.md`. Retain
the three smaller controls. Add dense cases to challenge the result,
including the spacing at which copying was slower in the original
size study. Use separate second-panel search JSON histories from
zero-based positions 96–127 to construct additional length cuts. For
each size use the first 12 long enough. Drop only an incomplete final
UTF-8 scalar. Some size cuts can share a prefix. This is a cost test.
It does not provide independent evidence about accuracy.

| Comparison | Panels |
|---|---|
| Unsampled | Previous 256-byte and 4 KiB sets |
| Close samples | Previous 16 and 64 KiB sets and new 48 and 56 KiB cuts |
| Wide samples | New 72, 88, 104, 224 and 288 KiB cuts |
| Coding | Final JSON requests, positions 32–63 |
| Search | Final requests on the second panel, JSON at 32–63 and literal at 64–95 |

## Decision

Time the same four profiles in 12 alternating rotations per input
panel, 672 rotations total. Use a separate fresh process per method.
Use one caller, no thread pool, 70 ms between launches, and the usual
CPU and build checks. Exclude setup and input construction. Record
first, next, after 64 MiB of unrelated reads and repeated passes.
For every timing verify the outputs against the saved answers.
Compute the ratio of median costs for each method on each profile
and panel. Then take the median ratio across each comparison group.

Require identical counts everywhere. On **both** wide and search
groups require at least 15% time saved, wins on at least 75% of
profile and panel pairs, and no median increase in estimated process
energy. On each of unsampled, close and coding groups tolerate at most
5% extra median time or energy. Report any slower panels and repeat
the timing calculation with at least three rotations at or below
10% background load. If any main criterion fails, keep the original
experimental scorer. Do not change any public default or binding.
