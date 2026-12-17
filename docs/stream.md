# Counting as text arrives

For small live updates, **keep the last pair open**. On 24 messages
split into roughly 16-byte chunks, carrying that boundary forward
reduced mean weighted error from **27.05% to 1.79%**. This includes
every intermediate count. Corrected took 13.2 ns per update. Exact
Tocolo streaming took 137 ns. Dividing an existing byte length by
four was still faster at 1.0 ns.

## The same 3,619 updates per family

| Method | Prefix error | Final error | ns per update | CPU J per million updates |
| --- | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | 16.30% | 15.69% | 1.00 | 0.0077 |
| Sum separate Corrected counts | 27.05% | 27.06% | 10.3 | 0.0816 |
| **Stream Direct** | **2.31%** | **2.09%** | **9.60** | **0.0665** |
| **Stream Corrected** | **1.79%** | **1.61%** | **13.2** | **0.0909** |
| Recount with Direct | 2.31% | 2.09% | 151 | 1.23 |
| Recount with Corrected | 1.79% | 1.61% | 237 | 1.88 |
| Tocolo exact stream | 0% | 0% | 137 | 0.874 |
| Tocolo regular recount | 0% | 0% | 2,166 | 14.14 |
| Tocolo sampled recount | 0% | 0% | 2,172 | 14.25 |

For each family, divide the summed absolute token misses by all
reference tokens at the observed updates. Average the four percentages.
The final column of errors counts only the last update per message.
Among prefixes of at least 20 tokens, 96.1% of Corrected estimates
landed within 5%. Later prefixes carry more weight in the first column.

## Effect of chunk size

| Approx. length | Append | Updates per family | Direct ns / error | Corrected ns / error | Exact stream ns | Corrected speedup¹ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 512 tokens | One scalar | 57,629 | 3.28 / 2.33% | 4.27 / 1.79% | 59.2 | 13.8× |
| 512 tokens | 16 B | 3,619 | 9.60 / 2.31% | 13.2 / 1.79% | 137 | 10.2× |
| 512 tokens | 128 B | 464 | 23.0 / 2.28% | 43.6 / 1.77% | 360 | 8.2× |
| 8k tokens | 128 B | 1,822 | 22.8 / 1.81% | 41.4 / 1.30% | 2,250 | 55.0× |
| 128k tokens | 4 KiB | 265 | 527 / 1.20% | 1,060 / 1.10% | 39,810 | 37.7× |

¹ Relative to exact streaming. Timings and energy are medians across
families. Speedups are medians of paired ratios. CPU energy comes from
macOS task counters. Apple M5 Max, three processes with five warm trials
per method, no overhead subtraction. At single-digit nanoseconds,
loop costs matter. The [complete report](stream.json) includes energy
and individual family results for all workloads.

The same 24 short messages are used in rows one through three.
They are predominantly ASCII. Splitting after every scalar generates
57,629 updates from 57,739 bytes. For larger chunks, split at the first
scalar boundary at or after the requested byte count. The last chunk
can be shorter. There are six medium messages and two long messages.

## What changes at the boundary

For a live chat, a caller often wants the token count **so far**. Adding
the estimated size of each new fragment independently overcounts across
word boundaries. Counting the whole prefix on every append repeatedly
pays for the same bytes. Even rounding a fraction of a token per append
can accumulate a large error.

The [prototype](../lab/stream.rs) borrows the fitted table and keeps a
running sum before rounding, a four-byte tail, a byte count and the current
repetition pattern. Total state was **48 bytes per open stream** on this
Mac, excluding the shared table. A copy is a checkpoint. No worker pool,
input retention beyond that tail, or heap allocation is needed.

An incoming byte can change the contribution of the last pair. Keep that
pair provisional, finalize it once its neighbor arrives and round the
cumulative sum only when returning a count. If a run of digits or a
repeated character breaks, the ordinary sum is already up to date. Empty
appends leave the state unchanged. Counts may fall when a new byte changes
the last prediction or ends a run.

Both incremental methods agreed at **all 255,196 checked updates**
with a separate, unsampled implementation of their own scoring rules.
This is consistency between estimators. The resulting token counts
still have estimation error relative to each tokenizer.

## Limitations and checks

- Each append must be valid UTF-8. Buffer incomplete scalars at the I/O
  boundary. Replace text by restoring a checkpoint before the edit and
  replaying the changed suffix. This is an append algorithm.
- The stream consumes all bytes once, so the final count can differ from
  the bounded single-call sampler on long strings. A single end-of-message
  count often favors that bounded sampler. The use case here needs every
  intermediate count.
- Fixed examples from the earlier energy study, with repeated prefixes.
  The small, overlapping panels illustrate the mechanics. They cannot
  establish general accuracy. The 128k result uses just two messages.
- GPT-5.5/o200k, Gemma 4, Llama 4 and Qwen 4. The exact Tocolo stream
  matched full recomputation on every prefix, and tiktoken or Hugging
  Face tokenizers independently checked every exact result.
- Each timed pass starts with empty state per message and observes every
  update. Prefixes and chunk boundaries are prepared outside the clock
  even for repeated full scans. Each timed sum had to match the audit.
  All inputs are raw text. These times exclude I/O and caller overhead.

[Measurements](stream.json) · [Reproduction](../lab/README.md#incremental-counts)
