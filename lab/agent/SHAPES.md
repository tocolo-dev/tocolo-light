# Can the same table size handle unusual tool output?

A post hoc check of the worst misses found repetitive punctuation,
terminal escape sequences, dense rows of identifiers, byte escapes
and long padded lines. Changing the start of a sample did little for
most of the largest coding errors. Treat the four original test panels
and the two [medium follow-up](MEDIUM.md) panels as development data
for this study. No text, token count, identifier, sample frequency
or model-specific rule from those cases enters the fit.

## Fixed computation

Keep the four-byte step at 32–128 KiB and mix24 everywhere else.
Keep both 65,536-byte arrays and the existing integer scoring,
rounding and run detection. Try one common calibration choice for
all profiles. Test only changes to table contents. Check the original
coefficients by giving every additional row zero weight. Require each
table and prediction to match the control.

## Additional supervision

Generate three sets without upstream text. Use the entire ASCII
punctuation and whitespace families for runs with spaces on either
side and no mandatory newline. Use programming language keywords
and numbered names or values to make expressions and lists. Use
generated numbers, aligned fields, binary escapes, terminal colors
and URL encodings of synthetic Unicode to make formatted data.
Keep the training scripts in version control. Deduplicate texts,
exclude exact matches with the earlier training, development and
held-out collections, and verify every count against an independent
encoder and pinned Tocolo. No downloaded or executed tool output.

Use the previously selected [passage fit](PASSAGES.md) with its
original solver and penalty. Include equal new weights of zero,
1/4096, 1/1024, 1/256, 1/64, 1/16, 1/4 and 1 per new example with
the existing normalization. Also compare each of the three sets
alone at 1/64 and 1/4. Keep all results, even if a fit fails.

## Selection and confirmation

Pool the six development panels for ranking, recording all six
separately. Require at most 2% additional WAPE and p99 in the pool
and at most 5% more WAPE on any one panel. Target fewer misses over
10%, a smaller largest absolute percentage error and at least 10%
less mean absolute error in tokens in the worst 1%. Among qualifying
methods minimize the geometric mean of ratios to control of WAPE,
p99, worst 1% mean tokens, maximum absolute percentage and count
above 10% (add 0.5 to each count for ratios). If all miss the targets,
label that outcome. Check the lowest score under the error allowances
that also improves the maximum percentage error and number over 10%.
If none do, retain the prior weights and report the study.

Before computing any further reference counts, reserve the next 512
[SWE-smith issues](SMITH.md), 160 [search questions](RECHECK.md) and
256 [multibyte search questions](NONASCII.md) after the previous
splits, skipping any overlaps. Freeze one candidate before scoring
these cases on 19 profiles with both renderings. Compare counts with
independent encoders and full Tocolo. Report paired impacts, both
tails, miss counts and uncertainty by issue. These are new questions
and issues from the same sources. Rare severe errors can be correlated
within an issue and have very low effective sample sizes.

If a new fit is selected, check unchanged or better speed in a
paired trial using the first 32 histories on each of the three new
panels, alternating format. Use eight balanced rotations across four
profiles, the same [timing guard](FIRST_PASS.md) and earlier Rust
workers. Compare the preceding weights, new weights, full and sampled
Tocolo. Check every timed output. Seek a median change of at most 5%
extra time and report process energy as secondary. No further
selection using the reserved results. This is a research check.
Keep hard limits exact.
