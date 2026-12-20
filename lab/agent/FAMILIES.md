# Does the same offline fit work across 19 profiles?

Keep model selection at initialization. After the
[model-blind check](ANCHOR.md) the question is how much of the
improvement from the five fitted families transfers to other ones.

## Training

Use the exact 130,706 training rows behind [the selected fit](PROSPECT.md).
This combines 14,173 compact and 14,173 literal agent additions, 59,373
packed historical windows, 17,814 grouped texts and 25,173 additional
documents. Do not use any test label to fit coefficients or change a
setting. Recount each text under all 19 independent reference encoders.
Check for any disagreement with the five existing columns and compare
the counts with full Tocolo. Preserve the existing weighting rule
using the mean of the original five counts to determine the per-text
multiplier, unchanged for all 19. Use the same alignment, starting
scores, 12 sweeps, rounding, bounds and regularization of one.

Parallelize by profile while sharing the immutable training features
in memory. Verify the five original `all4-1` outputs byte for byte,
including the eight-byte headers. Output one 128 KiB pair of tables
for each profile, with no changes to the library or public modes.

## Evaluation

Use both formats and the same inputs from [the eighth set](prospect_cases.json),
128 issues with eight additions each. All the input texts have been seen
in a preceding evaluation. Count 14 new profiles separately from the
five earlier profiles, whose previous results must be reproduced.
For each profile, check incremental and final counts against independent
references and the pinned full Tocolo. Compare original and adapted
Light on new tokens, the sampled final request and the final estimate
with a known seed. Include standalone bytes divided by four. Measure
changes in the same five and fourteen groups on the six other text
collections from that study. Check the [shorter histories](anchor_cases.json)
as a secondary diagnostic. These are transfer tests of a frozen method,
not new independent populations of agents.

Pass the main test on a profile only if both serializations have
growth and final sampled WAPE at most 5%. Seek at least a quarter
less growth error on the 14 new profiles. Also check drops of
more than 10% per addition and large token misses. Include individual
results even if they fail. Separately report each additional
collection and profile above 5% or worse than the original by more
than 0.25 percentage points. Use no CPU results from other profiles
as evidence of a measured speedup for a new profile.
