# Same predictions with fewer copies

[The frozen choice](recheck_choice.json) costs more than grouped Light
on long search requests. On this Apple build the optimized worker
copies 32 windows into one temporary and calls memcpy for another
576 bytes before scoring each group. This is 27 KiB of extra copying
at 1,536 windows. Try a reusable buffer, changes to address arithmetic
and two scores per load. The goal is to change cost alone. Preserve
the frozen choice and every result of the main experiment.

Compare the unmodified choice with seven implementations.

* `fill` fills a reusable 32-row buffer using the existing offsets.
* `word16`, `word32` and `word64` compute byte offsets in even
  increments and fetch 18 bytes. Score eight 4-byte keys.
* `pair16`, `pair32` and `pair64` fetch 20 bytes, covering the same
  keys with four 8-byte reads. The numeric suffix is the group size.

Use the same shorter-input path, weights, run handling, positions and
rounding. Check offsets for every index at sizes surrounding powers
of two. Include very large offsets that take the original slower
path. Verify equality with the original choice on boundary inputs,
development timing requests and all four reserved panels for 19
profiles. A mismatch invalidates the variant.

Use [the original cost panels](CHALLENGE.md) and four profiles. Use
eight balanced rotations, new processes, the same observer, launch
gap, pressure and reuse as before. Verify the outputs after every
timing. Seek at least 5% less median paired time on search and at
most 5% extra time on coding. Among methods meeting these criteria
minimize the geometric mean of search time and estimated process
energy ratios with 60% and 40% weights. All methods have identical
accuracy. Report time and energy separately. Do not select on
isolated extreme timings.

If a variant meets the criteria, repeat the comparison once on
[the same final timing sets](HEAD_TO_HEAD.md) without changing
the selection. Use the two search and two coding sets, applying the
same time criteria. Keep the original first-pass results separate.
These are additional costs on one host. No new model, trained
parameter, ABI or default selection.
