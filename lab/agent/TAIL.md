# Can we reduce large undercounts without another lookup?

The 19-profile [transfer study](FAMILIES.md) found two different problems.
Mistral Small overestimated scientific abstracts on average. At the same
time the new tables produced *more* large undercounts on Chinese passages
and scientific abstracts. This follow-up looks for a calibration change
that leaves the pack size, sampling, Rust code and API intact.

## Training only

Keep the 130,706 previous inputs. Try two changes in a factorial screen.

* Expand coverage with [CSAbstruct](https://huggingface.co/datasets/allenai/csabstruct)
  abstracts, joining sentences with spaces, and unique
  [CMRC 2018](https://huggingface.co/datasets/hfl/cmrc2018) contexts.
  Use only training splits, 513 to 65,536 UTF-8 bytes. Exclude duplicates
  with prior calibration, the six text collections used in the 19-profile
  evaluation and its coding additions. Add a squared-error weight of
  0, 1 or 4 divided by byte length to each new row. Weight 0 omits these
  examples. Use the same total for the two alignments as for the other
  rows of equal weight.
* Find large underestimates in the **training** design using the fixed
  `all4-1` coefficients. For each profile and alignment separately, if
  the unrounded score is short by more than 5% of the label and more
  than four tokens, multiply this row's weight by 1, 4 or 16. Compute
  these flags once. Do not modify any test input, fit a threshold on
  the test results or use the target value at inference time.

Keep the original reference point for the penalty, optimization algorithm
and all other choices from the [19-profile fit](family_fit.py). Require
the zero-extra, unit-multiplier control to reproduce every `all4-1` pack
byte for byte. Use the pinned full counter to verify independent labels.
Keep source data and research packs local. This experiment does not
establish redistribution rights.

## Development screen

Use exactly the six earlier long-text sets (387,657 profile and document
pairs) and the 128 coding issues in both formats from the prior 19-profile
comparison. Treat them now as development data. Measure the eight new
candidates and both previous tables with the same Rust worker. Compare
the number of shortfalls over 10%, the worst WAPE among 114 profile and
collection pairs, pooled WAPE and the number of overestimates over 10%.
Also check growth and final one-shot WAPE on each coding profile.

To advance, require at least 20% fewer large undercounts on the six
sets than `all4-1`, a maximum WAPE of 5% on each profile and collection,
no more than 0.10 percentage points increase in overall WAPE, and
no more than 10% more large overestimates. On the coding sets allow
no more than 0.10 points increase in pooled WAPE for each format and
metric. Keep each profile below 2% on those four tests. Among passing
candidates choose the lowest number of large underestimates, then the
lowest overall WAPE. If none pass, still check the best candidate
meeting the coding limits and the pooled error limit. Rank by most of
the 114 pairs below 5%, then fewest large underestimates. In this case
retain the old recommendation.

## Independent checks

Lock the choice before obtaining fresh labels. Use only unique texts of
513–65,536 bytes. Exclude the training rows and earlier screen inputs.
Compare all CMRC validation and test contexts (in that order) as one
collection. Separately select up to 2,048 abstracts dated 2024 or later
from [ymoslem's ACL collection](https://huggingface.co/datasets/ymoslem/acl-abstracts)
by SHA-256 of the text. Use the abstract only. This is a different genre
within scientific writing. Do not assume these Wikipedia-derived
Chinese datasets are independent at the article level.

Use 128 additional [OpenSeeker](SEARCH.md) questions after excluding
the 128 already used. Keep the same hash order and size rules, with
eight updates, both formats and no exact overlap with new training.
Test the original, `all4-1` and selected tables on all 19 profiles.
Require ≤5% WAPE on each profile and collection, and ≤0.10 percentage
points increase in pooled growth and sampled final WAPE per format
versus `all4-1`. Compare undercounts and overcounts above 10% and
bias. For the new non-agent texts seek fewer large undercounts and
no overall WAPE increase. Keep each document or question intact,
with its profiles together, in 10,000 paired percentile resamples.
These comparisons measure error only.
