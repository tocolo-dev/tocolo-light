# Keep both pair scores and one of their corrections

[Single-lookup results](results/one/accuracy.csv) looked promising on
some coding and multibyte data, yet even the best exhaustive scan had
1.48% validation error. Try a different way of cutting work. Keep the
two 64 KiB tables, [fixed training recipe](variance_base.json), existing
integer units, no new training or metadata. For each four-byte word
add the two ordinary pair scores, hash the word once, and count the
correction twice. This needs three score lookups instead of four.
Compare one correction per four pairs too. Do not assume that the
retained correction is representative in aligned or periodic data.

Use the first pair for each correction. Its position relative to the
whole document shifts as the sampled windows move. Preserve the same
positions as the earlier stratified and mirrored designs. Use 16 and
32 bytes per location with 16, 24 and 32 KiB total payload on large
requests. Keep the unchanged Pair128 scorer at sizes that would be
fully covered. For comparisons include the complete correction schedule
at the same positions and byte budgets. Use only the development and
validation data, and compare the compiled implementation with a direct
calculation for all 19 profiles. Assess the largest errors, both tails,
WAPE, p99 and misses over 5%. Speed tests must include both the two-
lookup candidate and the best plausible single-lookup methods.

Also test a second version which only changes the training prior. Reduce
the correction variance by fitting a single pair table to full training
documents, then transfer it to the pair half of the original design.
Keep the correction prior at zero. Optimize both halves together on
the same training data and retain the same penalty, 12 sweeps and range
of 16. This estimates how important it is to train for the proposed
execution pattern. No release, new library method or ABI change.
