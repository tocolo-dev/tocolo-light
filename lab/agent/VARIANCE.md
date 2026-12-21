# Fit for partial observation

A full-text fit can learn adjustments which cancel in aggregate but
disagree from one window to the next. This experiment asks whether we
can train some of that variation away *before* deployment. It makes
no change to the instructions, lookup sizes, score representation,
data touched or coverage at runtime.

## Loss

Choose a base recipe from [the passage experiment](PASSAGES.md) on
the earlier development and validation data. Freeze the recipe before
fitting any variance terms. Keep its integer solver and all its
observed targets. Add a zero-target training row whose score is the
difference of two windows from the **same training input**, sampled
independently with the same alignment. The expected squared difference
is twice the variance of a window score. Use the original family,
web and passage training texts only, omitting synthetic punctuation
tiles from this extra loss. Use no agent evaluation examples or labels.

For a source of length n bytes with loss weight a, estimate its count
with B hypothetical independent windows of width w. The variance of
the estimate is (n/w)² times the variance of a window divided by B.
Substitute B = f n/w, where f is the fraction sampled. This gives an
extra squared-difference weight a n/(2 w f). Split that weight evenly
between window draws. The actual estimator stratifies and uses many
different input lengths. This is a training approximation, so check a
range of strengths including weak regularization and zero.

Use one pair each of 16-byte and 32-byte windows for each alignment
and eligible text. Draw deterministic uniform starts using an offline
seed. Use strengths 0, 1/16, 1/4, 1, 4 and 16 in place of 1/f. Verify
the zero-strength coefficients against all 19 base profiles. Include
the same coding, shorter coding, earlier search and validation groups.
For each, report the full-scan error, sampled error and difference
from the scan. A smaller sampling deviation is only useful if the final
estimates also improve. Retain prior fits as candidates and check for
natural-text and rolling regressions. The four final panels stay sealed.
