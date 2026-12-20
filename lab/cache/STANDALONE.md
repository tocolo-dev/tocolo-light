# Can the small scorer stand on its own?

The sixth draw made the two-byte path appealing for inputs **over 512
bytes**, especially after intervening memory use. It still needed the
larger Compact pack for shorter inputs. Here the question is whether we
can drop that pack and the word lookup altogether. This comparison is
separate from [the primary](PROTOCOL.md) and [the follow-up](FOLLOWUP.md).

## Data and scope

[Selection](stand_inputs.py) and [digests](stand_inputs.json) were
committed in `3c0e70d` before labeling. All previous draws now count as
development data. Fit only the original eight calibration splits. Never
use an evaluation set to estimate a coefficient.

The new draw has 3,026 raw texts. It reserves additional UltraChat and
programming forum IDs, six other Rust crates, and MLQA paragraphs with
questions. For MLQA, remove earlier test selections and their question
IDs across languages. Retain at most one field per paragraph. Filter
all groups for exact normalized duplicates and for shared fragments
using the previous lab's 96-character probes. Similar writing or code
can still occur across samples.

* Primary panels are **chunks** (768 assistant replies and forum posts),
  **passages** (887 passages in seven languages), **code** (108 source
  files) and **dialogues** (192 complete serialized histories). Every
  text exceeds 512 bytes. Chunks and passages stop at 4,096 bytes.
* Separately test **questions** (564 multilingual questions up to 128
  bytes) and **requests** (507 user messages from 129 to 512 bytes) to
  find where the method fails. Include the weak results.
* Compare against the same pinned exact Tocolo export, Segmented,
  Compact and UTF-8 byte length divided by four rounded up. Require
  exact-reference parity on all 19 profiles. The same Kimi boundary
  limitation as the earlier draws applies. Inspect language and project
  slices and the worst misses. Use 4,000 paired bootstrap draws of texts
  with all profiles together.

## Candidates

[Plain](plain.rs) borrows one file with an eight-byte header. It predicts
two token starts at a time. Just as in the previous paired variant, one
load spans two overlapping windows. Ordinary texts over 128 bytes use one
alignment. For 1–128 bytes, average both alignments of this same scorer.
Keep the shared special-run, sampling and integer rounding logic.

| Name | Base score | Signed adjustments | Coefficient size |
|---|---|---|---:|
| plain32 | Low seven bits of each byte | Three-byte hash | 32 KiB |
| plain48 | Low seven bits of each byte | Three- and four-byte hashes | 48 KiB |
| plain80 | Both complete bytes | Three-byte hash | 80 KiB |
| plain96 | Both complete bytes | Three- and four-byte hashes | 96 KiB |
| plain128 | Both complete bytes | Four-byte hash | 128 KiB |

The first four candidates use 16 KiB per adjustment. The fifth uses a
64 KiB adjustment and the identical coefficients as the sixth draw's
two-byte variant. These pairs isolate the effects of losing the high
bits and adding another independent lookup. The footprint refers to
scoring tables. It excludes code, the text itself and shared run helpers.

Use the [fixed hashes](plain_packs.json). Validate long-input equivalence
of plain128 with the previous variant on earlier rows. Compare all short
and long ordinary scores with an independent calculation for texts with
more than ten distinct bytes. Include synthetic run and boundary cases.

## Decision and timing

The goal is a useful long-input specialist. Require at most **5% WAPE
in each of the 76 primary profile and workload pairs**, and at least
**10× speed over full Tocolo** in each of the 16 primary first-pass
comparisons. Check isolated calls under memory pressure separately.
Compare tradeoffs among the passing candidates using accuracy and latency
under pressure. No binding, stable default or upstream change follows
automatically. No retuning on this draw.

Use the [same load guard](PROTOCOL.md#what-counts-as-first-pass), first,
second, third, 64 MiB pressure and sustained runs. Nine balanced method
rotations per panel and timed profile. Use new processes and verify
answers. Also time the first 96 shuffled inputs one by one, with 0, 8
or 32 MiB of intervening reads. Average the per-input median times.
Time setup plus a single call separately on questions, passages and
dialogues, starting 28 fresh processes per profile, panel and method.
Compare file reads with embedding the pack. Launch and input parsing
remain outside the Rust timer.

As a sensitivity check on all three draws, repeat the first-pass summaries
for comparisons with at least three rotations where measured background
load peaked at or below 10%. Keep primary and sensitivity results separate.

## Application check

Would a service with an exact tokenizer already available save work?
Test [a one-sided prefilter](filter.rs) against checking everything.
If the estimate exceeds **110% of the token cap**, discard the candidate.
Check every remaining input exactly before admitting it. This protects
against admitting an oversized raw string. It can discard useful inputs
even with the 10% margin. Use only where losing a candidate is acceptable.

Compare exact checking, bytes ÷ 4, Segmented, Compact, plain48 and
plain128 with the same rule and six rotations of order. Include the
actual exact fallback in the timer. Run two separate tasks. For callers
who need the count of every fit, call `text_tokens`. For callers who
only need an admission decision, call `Counter::fits` instead. It may
be able to stop early. Compare each task to its own exact baseline.
Measure early discards and valid candidates lost on all 19 profiles.
Also verify the end-to-end results
of each timed counter. Use these fixed illustrative caps.

| Workload | Raw token caps |
|---|---:|
| Questions | 32 |
| Requests | 128 |
| Chunks and passages | 256, 512 |
| Code | 2,048, 4,096 |
| Dialogues | 2,048 |

Report the fraction of true fits lost, the share skipped and paired
first-pass speed. Do not pool budgets into a prediction for an unknown
production mix. These tests concern raw text and do not account for
template tokens, images or audio.

## First pass with an existing worker pool

For a caller that wants a vector of counts, compare the full Tocolo
`text_batch` API to a loop over `text_tokens` and to serial and parallel
loops for Segmented, Compact, plain48 and plain128. Return all counts in
order and verify the whole vector against the separate scoring run.

Use new processes with an initialized four-worker Rayon pool for all
methods. Do no work on the inputs before measurement beyond reading and
parsing. Time one pass in batches of 16 texts (including a partial tail),
then separately time an entire panel per batch in new processes. Include
allocation, worker scheduling and release of the output vectors. Light's
parallel loops allow chunks as small as four texts. Use the same ten
rotations for each profile, panel and batch size. Record process CPU
time and process energy alongside latency, including the worker threads.
This measures an already available pool. Never spawn workers per input.
Use this diagnostic to make recommendations for a batch API. It has no
effect on the primary criteria of the single-counter study.

### Startup scheduling note

Back-to-back process launches caused repeated load rejections during
the startup diagnostic. After five automatic stops, 16 of 24 blocks
were complete and 41 attempts had been rejected. Exclude that incomplete
schedule from the comparison. Rerun all 24 blocks with **6 ms between
worker launches**. This wait happens before process creation and outside
every measurement. Keep the inputs, order rotations, binary, timer
boundaries and load thresholds unchanged. This applies only to
`standlaunch`.

The filter diagnostic separately encountered 34 load rejections and two
automatic stops. Exclude its incomplete 85 of 432 rotations. Rerun all
432 and use the same schedule on all 480 ordered-batch rotations, giving
each independent worker a 70 ms gap before launch. The wait is outside
CPU, energy and latency measurements. No worker count, counter call or
load threshold changes. Primary passes and per-call pressure tests keep
their original schedule.

### Do we still need wide loads?

This later experiment uses the seventh draw as development data. Compare
the integrated Pair128 at `78d31b7` to five [equivalent loops](reads.rs)
in the [same benchmark binary](reads.py). Test the work needed to get
four consecutive bytes into the two table lookups. Keep table contents,
addresses, sampled positions and arithmetic fixed. Match every count on
the seventh and eighth draws for all 19 profiles plus the synthetic
boundary and repeated-text suite before timing.

* `windows` uses the standard four-byte window iterator.
* `direct` requests each key as an independent 32-bit word.
* `shifted` moves the start of the eight-byte read one byte forward.
  This puts the first key in the low 32 bits.
* `three` takes three overlapping keys per eight-byte load, then a final
  four-byte key to complete each block of 16 scores.
* `joined` reads four eight-byte words without overlap, joins the keys
  that span words with shifts and uses a final four-byte read.

The unrolled variants share a direct four-byte loop for short strings
and tails. The compiler can combine or split loads. The method names
refer to the source. Use the same first-pass protocol, including setup
and pressure measurements, seven order rotations, the four timed
profiles and six panels. Include regular full Tocolo as a reference.
Use the 70 ms launch spacing outside timers. This adds 168 rotations.

For a change worth testing in the core, require exact parity, at least
**5% median first-pass time saved** across the 16 longer comparisons
versus integrated Pair128, wins in at least 12 of 16, and no increase
in median process energy across the same comparisons. Check instructions,
performance on both shorter workloads and stability after 64 MiB of
pressure. A passing result justifies replication in a separate build
before changing the shared scorer. No new weights or accuracy fitting.
