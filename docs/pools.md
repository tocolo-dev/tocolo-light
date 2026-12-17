# When do extra CPU cores help?

**Keep ordinary counts on the calling thread.** If the application already
has hundreds of independent short texts or several long contexts, splitting
a batch can reduce completion time. In every trial configuration here,
the serial path used less CPU energy per input.

This experiment uses [Direct and Corrected](panel.md) on the same Mac
and raw text encoding as the GPT-5.5 panel. A persistent Rayon 1.12 pool
has already been created. Times include handing off work and waiting for
the complete result. The single-document test partitions actual scoring
windows. The batch test spreads independent documents across workers.

## From an ordinary caller

Times below are for the **entire batch**. Read the two time columns
from left to right. A smaller value on the right means the pool helped.
The last column divides parallel CPU energy by serial CPU energy. A value
of 1.10× means 10% more energy.

| Inputs available now | Scorer | Workers | Serial | Pool | Energy ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 ordinary | Direct | 4 | 0.072 µs | 5.30 µs | 126.56× |
| 1 ordinary | Corrected | 4 | 0.132 µs | 5.48 µs | 72.25× |
| 128 ordinary | Direct | 4 | 8.57 µs | 9.83 µs | 2.58× |
| 128 ordinary | Corrected | 4 | 16.09 µs | 13.55 µs | 1.97× |
| 512 ordinary | Direct | 4 | 34.24 µs | 18.82 µs | 1.49× |
| 512 ordinary | Corrected | 4 | 64.33 µs | 28.44 µs | 1.31× |
| 8,192 ordinary | Direct | 8 | 549 µs | 115 µs | 1.10× |
| 8,192 ordinary | Corrected | 8 | 1,043 µs | 198 µs | 1.06× |
| 1 long | Direct | 4 | 3.24 µs | 7.42 µs | 5.16× |
| 1 long | Corrected | 4 | 6.49 µs | 8.87 µs | 3.25× |
| 8 long | Direct | 4 | 25.78 µs | 16.73 µs | 1.79× |
| 8 long | Corrected | 4 | 52.58 µs | 24.51 µs | 1.43× |
| 40 long | Direct | 8 | 129 µs | 40 µs | 1.41× |
| 40 long | Corrected | 8 | 263 µs | 73 µs | 1.24× |

The Direct dispatch control on one ordinary input took 4.75 µs to send
the whole serial job through four workers. Splitting the calculation
increased the total to 5.30 µs. The handoff alone swamps a 72 ns count.

In the 8,192-item Corrected batch, eight workers delivered **5.28×**
throughput at 1.004 µJ per text, versus 0.946 µJ serially. More than
seven cores were busy on average. The experiment starts with the entire
batch in hand. Waiting to form a batch would add latency.

## From a caller already on the pool

A running worker can perform its own share and give the rest to the pool
without a fresh external dispatch. With four workers and one long context,
Direct dropped from 3.23 µs to 1.77 µs at 76% more CPU energy. Corrected
dropped from 6.59 µs to 2.61 µs at 37% more CPU energy. Ordinary single
requests were slower even with this advantage. This is a reason to let
an application with an existing pool choose its own policy.

## Controls and limitations

- The ordinary set is a shuffled sample of 8,192 texts from the 13,712
  [cross-family inputs](panel.md). Long inputs are the 40 mixed contexts
  of roughly 128,000 o200k tokens each. The scoring work is bounded by
  the existing 4, 8 or 16 KiB budget and two document endpoints.
- Each serial control and parallel counterpart saw the same inputs and
  table. Splits preserve byte alignment, neighboring context and sampling
  positions. Workers return integer sums. The caller extrapolates and
  rounds once. Possible digits and repeated runs take the serial fallback.
  Tests cover adversarial byte seams and compare per-document outputs
  and batch sums to the original measurements.
- The external caller waits synchronously for the pool. The internal
  caller participates in the same four-worker pool. The CPU meter covers
  all threads in the task, including scheduling costs. The median of
  five trials in each of three fresh processes gives one timing per
  process. We report the median across those processes.
- Results depend on machine, pool implementation, contention, batch
  composition and the amount sampled. These are throughput timings on
  warm in-memory data. They exclude queue formation and pool startup.
  [Full results](pools.json) include 2, 4 and 8 workers, the inside-pool
  control and [instructions to repeat](../lab/README.md#thread-pools).
