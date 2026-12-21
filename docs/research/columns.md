# Counting for several model families

There are two common uses for a list of models. A router can ask how
much the **same prompt** would cost under each model. A shared service
might instead have **many requests, each for one model**. The first
situation lets us share the work of reading the prompt. The second can
benefit from grouping related work if it is already waiting in a queue.

## One prompt, several estimates

**For all 19 families together, one shared pass was about 12–13
times as fast as invoking the same estimator 19 times** on the mixed
test. It also took about an eighth of the CPU energy per request.
For one family the single-model Balanced loop was faster.

In a [revised Fast](field.md) scan, each pair of bytes uses two
addresses. Every family needs the same addresses and different values.
We [transpose the tables](../lab/columns_benchmark.py) ahead of time.
All values for a given address sit next to one another, in model order.
At each address the [Rust loop](../lab/columns.rs) updates a small
array of partial sums. Balanced also uses a six-byte correction with a
fingerprint. The fingerprints are identical across families, so one
check tells us whether to include the corrections for every family.
This relies on a shared training set and layout. The builder checks
every fingerprint before sharing it.

Storing N families this way needs 19 N + 2 MiB of coefficients.
For all 19 families that is **363 MiB**, compared with **399 MiB**
for individual tables. A client that wants one model still needs
just 21 MiB. The build used for validation loads both layouts together.

The two scans advance one pair at a time or unroll the main loop
four times. An array of all results is materialized for each timed
request in both the serial and shared implementations. We use safe
Rust on one thread, with no explicit vector intrinsics. The code uses
a fixed family count at compile time. Model resolution, startup,
loading and transposition are outside these measurements.

The table shows the entire time for each request in nanoseconds on
one M5 Max. We use four pairs per inner iteration for Fast and one for
Balanced throughout. Energy is in microjoules per request for Balanced.
Both shared loops produce all N answers. Divide the time by N only
if you want an amortized cost per answer.

| Families on mixed prompts | Fast serial | Fast shared | Balanced serial | Balanced shared | Balanced serial µJ | Balanced shared µJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 126 | 124 | 287 | 402 | 2.00 | 2.79 |
| 4 | 589 | 161 | 1,734 | 751 | 9.52 | 5.66 |
| 8 | 1,364 | 194 | 4,912 | 824 | 23.75 | 6.24 |
| 16 | 3,722 | 325 | 15,237 | 1,209 | 63.89 | 7.34 |
| 19 | 4,726 | 404 | 18,783 | 1,461 | 78.85 | 9.83 |

Serial time grew more than proportionally as more families competed
for cache. With four families the shared Fast path needed just 35 ns
more than the ordinary one-family estimator. With 19 families, Fast
used 3.30 µJ for all results, versus 26.73 µJ in sequence. Unrolling
Balanced four times saved only 11 ns on this row and raised energy to
10.49 µJ.

| All 19 families, other prompts | Fast serial | Fast shared | Balanced serial | Balanced shared |
| --- | ---: | ---: | ---: | ---: |
| Short texts | 2.38 µs | 0.197 µs | 7.73 µs | 0.585 µs |
| SQL and science | 1.87 µs | 0.138 µs | 5.71 µs | 0.412 µs |
| Near 128k tokens | 27.39 µs | 2.70 µs | 738.16 µs | 60.99 µs |

## Rotating requests

The other test assigns the first text to the first family, the next
text to the second family and so on in a cycle. It then processes
exactly the same requests grouped by family. Both versions call the
scalar estimator once per text. The test excludes sorting, waiting for
a batch and restoring output order. The input string access patterns
also change. This comparison measures the effect of request order in
this particular batch.

| One requested family per mixed prompt | Fast rotating | Fast grouped | Balanced rotating | Balanced grouped |
| --- | ---: | ---: | ---: | ---: |
| 4 active families | 171 ns | 150 ns | 460 ns | 358 ns |
| 8 | 193 ns | 166 ns | 683 ns | 474 ns |
| 16 | 262 ns | 206 ns | 1,036 ns | 619 ns |
| 19 | 278 ns | 196 ns | 1,082 ns | 663 ns |

For a caller needing one answer from 19 families, this was a 39%
time saving for Balanced when work was already grouped. That is a
different gain from the 12.9× speedup when all 19 results were
actually needed. Waiting to form a batch can erase the saving.

## Verification

We compared counts with the frozen scalar version at 1, 4, 8, 16 and
19 families on the [mixed test](transfer.md) and at 4 and 19 families
on [short texts](field.md), [SQL and science](queries.md) and inputs
near 128k tokens. Across both modes there were **6,637,376** scalar
answers to check per loop variant, including repeated widths.
Every answer matched. This establishes equivalence to the estimator.
The original estimates can still differ from the true counts.

The [worker](../lab/columns_bench.rs) checks every result in Rust and
sends one lane back for independent verification. Report generation
also checks every rotated and reordered count against the corresponding
scalar prediction. See the [results](columns.json), [energy method](energy.md)
and [reproduction steps](../lab/README.md#multi-family-counting).
The [follow-up](rows.md) changes how the shared fingerprints and
corrections are stored and checks every result against this scan.
