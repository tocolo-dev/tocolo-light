# Can the cheaper scorer keep more of the correction?

Doubling every other hash score adds the difference between the
retained and omitted corrections to the original estimate. Its sign
depends on alignment. Training the pair half first helped on the old
multibyte search data but hurt [other validation cases](results/alternate/accuracy.csv).
Try a softer penalty that preserves the original statistical prior.
This is a last offline refinement for the same cost trial. Do not
add another estimator or a new timing-dependent adjustment.

Use the same supervised texts, scores, reference counts and weighting
as [the retained base recipe](variance_base.json). For a correction
cell j with training feature count c and row weight a, add a penalty
on its squared value with coefficient b = strength × sum(a × |c|).
Apply this to the hash table only. If signs of retained and omitted
corrections were independent, this would approximate the extra
expected squared error. The real sampler alternates, so the approximation
can over- or under-penalize correlated text. Check rather than assume.

In a coordinate update relative to prior p, subtract b × p from
the numerator and add b to the denominator. Retain the original
penalty towards p, clipping, 12 sweeps and all scoring code. Compare
strengths 0, 1/16, 1/4, 1, 4 and 16. The zero strength must reproduce
the unchanged base. Compare the full and partial schedules for all
19 profiles on development and validation only. Require consistent
benefits at a fixed layout to consider a change. Keep all fresh
panels sealed.
