# What does an initialized Rust caller actually save?

Use the version of Pair128 that survives [the most recent test](SCALED.md).
Whichever implementation wins, do this comparison once without another
selection round. Link that version directly. Keep raw agent text, counts and
packs local. As in the earlier studies, no media, provider framing, I/O,
binding overhead or billed-token claims.

## Three long-request workloads

Use final requests in the previously labelled histories. These exact
serializations are separate from the grouped-read timings. Some underlying
histories contributed other formats or length cuts to earlier studies.
This measures practical cost on known data, without claiming a new accuracy
holdout. Use 32 requests on each panel, in frozen order, zero-based.

| Panel | Histories | Format |
|---|---|---|
| Coding | 96–127 | compact JSON |
| Search | first panel, 32–63 | literal message bodies |
| Search 2 | second panel, 0–31 | compact JSON |

Use GPT-5.5, Gemma 4, Llama 4 and Qwen 4. Check against the saved counts
and independent encoders. Verify that full Tocolo and Tokenizers 1.0.0
produce the reference lengths, that full Tocolo's listed exact fallbacks
are correct and that the experimental scorer returns its earlier predictions.
Check the number of times the default sampler uses exact counting.

## Two ways of timing

1. Time the first traversal per process, after 64 MiB of unrelated
   reads, and in steady reuse. Include full Tocolo, its standard sampler,
   the experimental Rust counter with `all4-1` packs, Tokenizers 1.0.0
   with ordinary-text settings and an ID buffer, Unicode scalar count
   divided by four and UTF-8 byte length divided by four. Repeat only
   the length-only heuristic 1,024 times for clock resolution. Use
   12 rotations, balancing the starting position of all six methods.
   Use the existing 70 ms gap between processes outside the timers.
   Report time and estimated process energy, including the approximate
   empty-command floor. Tokenizers writes the IDs. Both Tocolo libraries
   only return a count. Use the same four-thread Rayon pool for full
   Tocolo as in the size study. Light has one caller.
2. Give each request its own timer. Compare both full Tocolo counters,
   Pair128 and counting scalars. Use four rotations with each of the four
   methods first once. Alternate between zero and 32 MiB of unrelated
   reads immediately before **each** count outside its timer. For each
   request take the median time across rotations. Report the median
   and the 95th percentile across those 32 values, plus per-request wins.
   Do not report an energy ratio for the isolated calls. The unrelated
   work between counts would overwhelm this signal.

Use the normal build and CPU checks on all 144 first-pass and 48
single-call rotations. Confirm output in every measured process.
Report which profile and panel pairs meet 10× speed over regular
Tocolo and at most 5% WAPE on the same data. Also compare to sampled
Tocolo, recompute first-pass speeds using at least three rotations at or
below 10% background load, and disclose the limitations of the tiny
tails and the one-machine test. Do not use these results to retune.
