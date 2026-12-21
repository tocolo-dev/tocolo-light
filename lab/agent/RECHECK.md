# Grouped Pair128 reads under a time and accuracy priority

Re-test only the exact [scaled implementation](SCALED.md) from
`8995699480ebf638653174699c6aa056c333e2fc`. The old gate failed and
the [order check](PLACEBO.md) identified an effect even with identical
code. Both outcomes stand. This prospective test prioritizes first-pass
time and accuracy. Keep energy as a diagnostic and flag increases over
10%. Use `7317016f35922184c1af1e40c0cb333164b133fe` as the reference,
same 19 family weights and same public API. Use the actual experimental
Rust crates, one process per method, one caller, and no internal threads.

## Freeze the splits before obtaining any new reference counts

Use [OpenSeeker shard 3](https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data/blob/4354b22a7f2119d668785c8a90e9eafcfaffbd7f/default/train/0003.parquet).
Exclude questions from the entire earlier shard 6. Deduplicate questions
and full requests. Require at least 64 KiB before eight additions as in
[SEARCH.md](SEARCH.md). Exclude any exact rendered piece or full request
in the two earlier fitting sets. Sort by SHA-256 of the question with
prefix `Light-recheck/`. Keep JSON and literal forms of a question
together. Take the first 128 for timings, the next 256 for validation
and the next 512 as a locked final test. Also reserve all remaining
eligible [coding issues](PROSPECT.md) after excluding IDs already used,
the two training sets and the same exact overlaps, with at least 32 KiB
before eight additions. Keep these for the locked test too.

No fitting coefficients on these data. Do not use final labels or inspect
final errors until an accuracy choice is frozen separately. The earlier
four agent panels are development data. Compare first-pass predictions
with independent tokenizer counts, using complete questions as resampling
units across profiles and renderings. Track both directions of error,
percentiles and maxima alongside token-weighted absolute error.

## Efficiency decision

* Use timing questions 0–31 as JSON and 32–63 as literal. Make UTF-8
  prefixes from positions 64–127, taking up to 12 long enough at each
  of 48, 56, 72, 88, 104, 224 and 288 KiB, discarding only incomplete
  trailing code points. Use the 32 prior coding JSON requests at
  positions 96–127 and the four [scaled size controls](SCALED.md).
  Include that study's synthetic boundary and run checks.
* Require identical tokens and metadata on every case in all 19
  profiles. For coding require previous counts too. Alternate launch
  order for 16 rotations of each group/profile, separate launches by
  70 ms and keep the existing 30 s compiler/test and CPU guard.
  Check answers on every rotation. Use the same four timing profiles
  and measures as [SCALED.md](SCALED.md).
* For each panel/profile compute the ratio of median times within
  each launch order, then their geometric mean. Take the median of
  these ratios per comparison group. Also show pooled ratios, process
  energy, cycles, instructions, reuse, pressure and low-load sensitivity.
  Show any slower comparisons. Use the same groups as [STAGED.md](STAGED.md).
  Require 15% median time saved and at least 75% wins on each of search
  and wide, with at most 5% median extra time on each of unsampled,
  close and coding. Adopt only in the experimental Rust scorer on success.
* Separately time individual requests on the three agent panels in
  eight more balanced rotations with no deliberate pressure and eight
  with 32 MiB of unrelated reads before each call. Show median and
  95th percentile time including slower results. Only the timed count
  is inside the clock. This diagnostic does not determine adoption.
