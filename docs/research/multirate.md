# Which parts of the calculation need every sample?

**Scoring every byte still left about 2% weighted error** on intact
documents. Sampling accounts for only part of the error. With Fast
the full pass lowered error from 3.86% to 2.70%, and with Balanced
from 2.52% to 2.00%. In both cases the difference was larger on
assembled contexts.

## Comparing equal numbers of table lookups

We kept the same score tables and changed which parts of the
calculation run at each position. The two rows in each pair have
the same number of lookups on sampled interiors. For example, the
2 KiB sparse version applies both corrections in half its windows,
and the 8 KiB sparse version in a quarter.

| Interior lookups | Scoring rule | Intact documents | Near 8k tokens | Near 128k tokens |
| ---: | --- | ---: | ---: | ---: |
| 2,048 | Candidate Fast | 3.86% | 3.18% | 2.95% |
| 2,048 | Sparse, 2 KiB | 3.51% | 3.11% | 2.87% |
| 3,072 | Balanced, fixed 2 KiB | 3.42% | 3.39% | 3.34% |
| 3,072 | Sparse, 4 KiB | 2.93% | 2.34% | 2.44% |
| 4,096 | Fast, fixed 4 KiB | 3.28% | 2.23% | 2.60% |
| 4,096 | Half the corrections, 4 KiB | 2.76% | 2.14% | 2.38% |
| 6,144 | Balanced, fixed 4 KiB | 2.87% | 2.23% | 2.35% |
| 6,144 | Sparse, 8 KiB | 2.52% | 1.63% | 2.04% |

On the 832 intact documents, the 2 KiB sparse version increased
the share within 5% from 69.95% to 75.02%. Its error reduction was
0.35 percentage points with a paired 95% interval of 0.22 to 0.47.
For 8 KiB sparse versus 4 KiB fixed Balanced the reduction was also
0.35 points with an interval of 0.22 to 0.50. The same pattern held
on the 567 documents large enough to exceed every cap, where only
the sampling and scoring rules differ.

## Fixed budgets and the cost of skipping text

| Method | Intact documents | Within 5% | Near 8k tokens | Near 128k tokens |
| --- | ---: | ---: | ---: | ---: |
| Candidate Fast | 3.86% | 69.95% | 3.18% | 2.95% |
| Fast on all bytes | 2.70% | 84.82% | 1.46% | 1.44% |
| Candidate Balanced | 2.52% | 85.53% | 1.50% | 1.31% |
| Balanced, fixed 8 KiB | 2.31% | 89.42% | 1.48% | 2.15% |
| Balanced, fixed 16 KiB | 2.15% | 91.14% | 1.01% | 1.31% |
| Balanced on all bytes | 2.00% | 91.61% | 0.81% | 0.72% |

Only the third column measures the fraction of individual intact
document estimates inside 5%. The other numerical columns are mean
family weighted errors. The [intact documents](documents.md) and
[assembled contexts](transfer.md) differ substantially in composition.

At 4 KiB, shrinking Balanced windows from 64 to 16 bytes lowered
error from 2.87% to 2.67% on intact documents. That also helped
on the 8k contexts, from 2.23% to 1.84%, and on the 128k contexts,
from 2.35% to 2.24%. Shorter windows spread the same payload across
more places. They also need more offset calculations and lookaround.

## Measured time and energy

**On intact documents, an 8 KiB sample with one quarter of the
corrections used 71% of Balanced's time and 74% of its CPU energy.**
Across all 19 families they both averaged 2.52% weighted error.
The share within 5% was 87.54% for the sparse calculation and
85.53% for Balanced. On much longer assembled inputs the larger
budget of ordinary Balanced did better.

Here all columns use the same four families. The error numbers can
differ from the broader 19-family results. Each timing is for one
complete document on an Apple M5 Max. Speed and cost ratios use
paired measurements before taking the median.

| Intact documents | Error | µs/call | CPU J/million | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Candidate Fast | 4.00% | 0.85 | 5.98 | 424× |
| 2 KiB, half the corrections | 3.57% | 1.10 | 7.45 | 321× |
| 4 KiB, quarter | 2.98% | 1.40 | 10.00 | 259× |
| 4 KiB, half | 2.84% | 1.91 | 13.55 | 190× |
| **8 KiB, quarter** | **2.55%** | **2.56** | **18.85** | **141×** |
| 4 KiB, all | 2.95% | 2.72 | 18.77 | 133× |
| Candidate Balanced | 2.57% | 3.62 | 25.54 | 100× |
| 8 KiB, all | 2.36% | 4.76 | 34.05 | 76× |
| 16 KiB, all | 2.18% | 8.04 | 58.87 | 45× |
| Balanced on all bytes | 2.02% | 15.98 | 118.37 | 23× |
| Regular Tocolo | 0% | 361.03 | 2,515.14 | 1× |

Equal numbers of lookups did not ensure equal time. The 2 KiB sparse
version ran slower than Fast. Shortening the windows to 16 bytes at
4 KiB raised the cost of the all-corrections calculation to 2.95 µs
and 20.04 CPU joules per million calls.

| Near 128k tokens | Error | µs/call | CPU J/million |
| --- | ---: | ---: | ---: |
| Candidate Fast | 2.95% | 0.83 | 5.66 |
| 4 KiB, quarter | 2.44% | 1.61 | 10.46 |
| 8 KiB, quarter | 2.04% | 3.18 | 20.82 |
| Candidate Balanced | 1.31% | 11.68 | 76.23 |
| Balanced on all bytes | 0.72% | 293.47 | 2,130 |
| Regular Tocolo | 0% | 719.00 | 23,587 |

The full scan was only 2.42× as fast as regular Tocolo on these
inputs. The CPU energy ratio was 11.05× because the regular counter
used multiple cores. That difference shows why we keep both metrics.
The [combined experiment](policies.md) tests whether varying the
budget with length can retain more of this accuracy.

## Why spread the same work over more text?

A local Balanced prediction has three terms. A three-byte table first
scores a pair of bytes using their left neighbor. Four-byte and six-byte
corrections add more context. A 4 KiB interior sample contains 2,048
pairs and costs 6,144 table lookups. That gives us an alternative
allocation of the same lookups.

* Read 8 KiB, scoring 4,096 pairs with the first table.
* In one out of every four sample windows, also apply the two
  corrections. This adds 2,048 lookups.
* Multiply the sampled corrections by four to compensate for the
  lower coverage. Keep the real endpoint scores unchanged.

This can help if the three-byte score varies much more than the
corrections. It can hurt if the corrections are themselves noisy
or if the selected windows happen to be unrepresentative. Equal
lookup counts also need not have equal latency. They can involve
different amounts of memory traffic, address arithmetic and branching.

## How to reproduce the comparison

The [Rust implementation](../lab/multirate.rs) uses the same frozen
tables for every method. We test coverage of one half and one quarter
of the 32-byte windows. The choice of which window to correct in each
group is deterministic and separate from the choice of its position
in the text. One variant samples both corrections. Another always
applies the four-byte correction and samples only the six-byte term.
Documents that fit the dense budget get ordinary full Balanced scores.

The fixed-budget controls use 64-byte windows. At 4 KiB we also
compare 16, 32 and 128 bytes per window with all corrections enabled.
The previous Fast and Balanced routines run in the same executable.
A 64-byte control using the new code has to return identical counts
to the ordinary Balanced routine at the same budget. Full Fast uses
an incremental session in one push. Full Balanced keeps the regular
shortcuts and scores every interior pair on ordinary text.

The [audit](../lab/multirate_report.py) checks outputs against the
prior implementations, then reconstructs the lookup contributions in
Python for selected long texts. Paired intervals resample intact
documents within source. All workloads are validation data. Timings
use o200k, Gemma 4, Llama 4 and Qwen 4 on an Apple M5 Max with the
[standard meter](energy.md). Only the intact documents are also
scored across all 19 families.

[Aggregate report](multirate.json) · [Reproduction](../lab/README.md#sampling-corrections-at-a-lower-rate)
