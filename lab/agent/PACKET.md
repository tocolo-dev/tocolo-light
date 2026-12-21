# How much of the time saved can we spend on accuracy?

On earlier agent histories the [training experiment](WEB_FIT.md)
reduced large overestimates. Among its six new fits, `web444` had the
lowest search WAPE with the original sampler. It still had 24 undercounts
over 5%, up from six. Freeze this fit across all 19 profiles and all
request lengths. Compare the original weights and scorer, grouped reads
alone, the new weights alone on grouped reads and alternative layouts
that can fetch 14 bytes of payload plus two bytes of context in 16 bytes.

## Development timing

Use the three agent inputs from [RECHECK.md](RECHECK.md), including the
same 32 coding histories and two disjoint sets of 32 search histories.
This is a repeated workload for comparing cost. Do not obtain any new
accuracy evidence from it. Include 14 methods in a balanced order so
that each method visits each position once per workload and profile
and every ordered pair occurs consecutively once. Use four profiles,
14 rotations, fresh processes, 70 ms between launches, single caller
and the same CPU guard. Verify every timed output. Compute first-pass
ratios of medians per workload and profile. Show repeated time and
energy as secondary measures. Check every implementation against direct
integer calculations on the earlier development requests.

| Name | What it changes |
|---|---|
| before, after | Reference at `7317016` and the [scaled read loop](SCALED.md), original weights |
| calibrated | Grouped reads, `web444`, same budget and estimates as the next row |
| same | 34 bytes per load group and precomputed fractions, original 32-byte payload |
| p14s | 16-byte reads, 1,024 locations on large requests, stratified phases |
| p14x, p14q, p14m | 16-byte reads, 1,536 locations, then larger groups or mirrored phases |
| p14y | 16-byte reads, 2,048 locations |
| p16, p16x, p16q, p16y | 18-byte reads, 1,024, 1,536, 1,536 and 2,048 locations |
| p30x | 32-byte reads, 1,024 locations, mirrored phases |

Use one half the locations at 32–128 KiB, one quarter below. Keep full
coverage for the original small inputs. The alternatives are private
cost and accuracy experiments. A new sampling budget would also need
appropriate reporting in a public implementation.

## Independent accuracy

Validate the predeclared timed methods on the 256 reserved search
questions. Report the 95th and 99th percentiles of absolute percentage
error, WAPE, largest errors in both directions, cases outside 5% and
10%, undercounts of at least 512 tokens and mean of the worst 1%
of absolute token errors. Compare with the current full and sampled
Tocolo and length controls. Preserve all methods in the results.
The 512 new search questions, 37 remaining coding issues and the
[separate coding source](SMITH.md) stay locked.

Seek a point that saves at least 15% vs the original loop on search,
keeps coding within 5% of that loop, lowers search WAPE and p99 by
at least 20% each, and reduces the mean absolute cost of the worst
1% of errors. Check worst individual shortfalls and the frequency
of large misses separately. If no extra sampling candidate meets this
tradeoff, also consider a change confined to the weights. Give preference
to more accurate candidates at similar latency. Any refinement informed by
the validation data requires its own trial before the final test. Record
one selection before opening the three locked panels. No release or
default change is part of this experiment.
