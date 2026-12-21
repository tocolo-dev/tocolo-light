# Keeping the fingerprint next to its corrections

The [first multi-family scan](columns.md) could estimate the same
text for many families in a single pass. Each Balanced step still
had to fetch both the corrections and a shared fingerprint from
different places. The next question was whether these reads could
be combined without changing any count.

## What improved

For **four** families at a time, a copy of the fingerprint in each
lane almost halved the cost of Balanced. For **19**, a separate shared
fingerprint was still fastest. Both give exactly the same estimates.

The table shows the cost of returning all N answers for a single
prompt on an Apple M5 Max. Each cell gives nanoseconds followed by
microjoules. All four layouts here use 32-bit accumulators and process
one pair per inner iteration.

| Mixed prompts | Separate | Adjacent | Padded | Copies |
| --- | ---: | ---: | ---: | ---: |
| 4 families | 716 / 5.69 | 1,093 / 7.21 | 1,153 / 7.49 | **382 / 2.92** |
| 8 families | 805 / 6.22 | 1,267 / 8.87 | 1,375 / 9.38 | **671 / 4.24** |
| 16 families | **1,106 / 7.31** | 3,104 / 18.84 | 3,660 / 19.91 | 3,206 / 14.55 |
| 19 families | **1,456 / 10.09** | 4,116 / 23.78 | 4,404 / 24.42 | 4,684 / 22.12 |

On four families, Copies also cut the [short input](field.md)
time from 313 to 158 ns and the long input time from 28.0 to
17.6 µs. It requires an extra 6 MiB for the duplicate fingerprints.
Separate won at 19 families on all three workloads, even against the
best variants using narrower accumulators or four pairs per loop.
The crossover may depend on the CPU and compiler. This experiment
changes only the multi-family Balanced loop.

## Layouts

There are 2,097,152 potential slots. N is the number of families
evaluated together. All variants share the same transposed 17 MiB
of primary coefficients per family.

| Method | Contents of a correction row | Bytes per slot |
| --- | --- | ---: |
| Separate | N signed deltas, with one fingerprint in a separate array | N + 1 |
| Adjacent | N signed deltas followed by one fingerprint | N + 1 |
| Padded | Same format, padded to a power of two | next power of two after N |
| Copies | N signed deltas followed by N copies of the fingerprint | 2 N |

The [Rust implementation](../lab/rows.rs) tests integer addition
using 32 bits throughout or accumulating up to 32 local scores in
16 bits first. The latter reduces the size of each lane. One score
is between −448 and +572, so no temporary sum can overflow a
signed 16-bit integer. The total, interpolation, rounding and clamp
are unchanged. The padded variants use the same scalar check for
all deltas. Copies compares the tags separately for each lane. We
also unrolled the adjacent 32-bit loop four times.

Rows are rearranged once, outside the timed loop. The benchmark
compares every answer to the previous multi-family scan and checks
the first lane against the original scalar run. The clock includes
producing the entire result array. All implementations use safe
Rust and one thread. These are measurements of the earlier revised
calibration, including its original digit policy. The [measurement
protocol](energy.md) uses three fresh processes with five rotated
trials each, with setup and transposition outside the timed loop.

[Measurements](rows.json) · [Procedure](../lab/README.md#adjacent-fingerprint-rows)
