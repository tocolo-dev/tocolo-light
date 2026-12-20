# First-pass test plan

This plan and the coefficients were frozen before scoring the fifth draw
([selection and input hashes](fresh.json), commit b9a0491). Older draws,
including the short-text and context studies, are development evidence here.
All claims concern raw UTF-8 text. There are no chat templates or media fees.

## Candidate and decision

Test exactly one new counter, experimental Compact at
`fd0f2216c585ac105342946e5e098ef9580c6f35`, with the 19
[pack hashes](compact_packs.json). No routing, per-panel calibration or
changes to the weights after scoring. A 64 KiB adjacent-byte table plus a
1 MiB five-byte correction predicts two positions per step. The short path
adds a 1 MiB three-way word table with 17-bit fingerprints. Retain the
shared Segmented traversal and sampling policy.

The primary question is which **workloads** clear both 10× first-pass speed
over exact Tocolo and at most 5% weighted absolute percentage error (WAPE).
Count passes on the *same* profile and panel. Also show all misses.
The primary panels are commands, English intents (clinc), short prompts and
mixed text. Medium prompts, Rust and long contexts are separate diagnostics.
Do not turn a large volume of long texts into a proxy for short requests.

* Check independent reference implementations against the pinned Tocolo
  export `727ecc034567bf57aceb989735b300f9329d9856` for every string and
  all 19 exact-reference profiles. Investigate any difference before
  accepting a label. Compare regular, sampled with defaults, Light v3
  Selective, Segmented, Compact, UTF-8 bytes / 4 and scalar values / 4.
  Round both divisions up. Verify every timed worker's answers.
* Report 100 × sum of absolute count errors / sum of reference tokens,
  both by profile and pooled across the panel. Include absolute token
  errors and tail risks. For pooled error intervals, resample source
  IDs 4,000 times with the 19 profiles together, keeping translations
  of the same command together. The intervals describe sampling variation
  within a panel and do not guarantee transfer to other datasets.
* Time profiles 0, 5, 8 and 11 (o200k, Gemma 4, Llama 4 and Qwen 4).
  Use seven rotations of method order for every pair of profile and panel.
  The primary latency is median first traversal time divided by input
  count. Compare medians within each pair. Also show the variability of
  paired ratios. Use no cross-machine extrapolation.

## What counts as first pass

Launch one clean Rust worker per method in every rotation. Time the first
complete traversal after counter creation and input parsing, with no
calibration pass. Separately measure construction (including reading
external packs, excluding process launch and parsing), traversals two and
three, one traversal after touching an unrelated 64 MiB buffer and repeated
traversals with the same counter. Filesystem pages may be resident. None
of this guarantees a hardware cache flush. The worker in [compare.rs](compare.rs)
is fixed for both parity and timing.

Also measure re-entry on the first 192 shuffled English intents and mixed
inputs in batches of 1, 8 and 64, after 0, 8 or 32 MiB of intervening reads.
Use the median of four rotations for each batch before summarizing.
The clock cost matters for short calls. Include the bytes / 4 control.
Keep setup, re-entry, first traversal and repeated throughput distinct.

Use macOS process CPU time and estimated process energy for the primary,
pressure and repeated sweeps. Include worker threads. Report the cost of
empty requests as a noise check. Exclude setup from these counters.
Avoid interpreting differences near this floor or treating them as wall
power measurements.

Use the read-only host observer and SingleGate. Require 30 seconds free
of observed compilers and competing Tocolo jobs, at most 15% total load
for 3 seconds before measurement and at most 18% background load during
it. Discard the entire rotation if a job overlaps, a load check fails or
coverage lapses. Retry without stopping anyone else's processes. Revisit
the observer trace after measurement. The observer samples periodically
and cannot rule out all short-lived activity.
