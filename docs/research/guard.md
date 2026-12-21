# Counting repeated separators in mixed text

**Separating long runs cut error on the formatting test from 15.51%
to 5.39%.** On natural Chinese sentences the stricter eligibility
rule alone helped, reducing error from 5.21% to 5.11%. The average
remained above 5% on both tests. Short, isolated sentences and
inserted runs are useful exceptions to the lower averages on
[everyday requests](policies.md).

The [next experiment](phrases.md) checks whether discounts for
two to four consecutive Han characters help on short texts.

## Results on the two new tests

Both columns of weighted error give every tokenizer family the same
weight. The last column counts estimates more than 50% away from
the reference among 33,028 stress cases with at least 20 tokens.

| Rule | Natural sentences | With insertions | Large misses |
| --- | ---: | ---: | ---: |
| Bytes ÷ 4 | 23.19% | 30.79% | 3,796 |
| Characters ÷ 4 | 59.97% | 54.88% | 22,911 |
| Fast | 6.66% | 8.41% | 348 |
| Selective | 6.44% | 8.09% | 336 |
| Balanced | 6.38% | 6.65% | 3 |
| Original Routed Balanced | 5.21% | 15.51% | 2,427 |
| Require more Han text | 5.11% | 8.72% | 481 |
| Check for disagreement | 5.28% | 7.26% | 5 |
| Fall back on periodic bytes | 5.11% | 7.16% | 3 |
| Price runs separately, Fast | 5.11% | 5.61% | 0 |
| Price runs separately | 5.11% | 5.39% | 0 |
| Selective with script checks | 5.11% | 5.39% | 0 |

The detailed split improved average error over Routed Balanced
in all 19 families on both tests. The gain was 0.100 percentage
points on natural sentences, with a paired 95% interval from 0.023
to 0.185. On stress inputs it gained 10.12 points, from 9.25
to 11.02. Compared with ordinary Balanced it improved the weighted
error of 16 families on the stress test and made 11,360 individual
counts worse. Its largest miss for references of 20 or more tokens
was exactly 50% on that test.

On natural sentences, 28,864 of the 38,418 reference counts were
below 20 tokens. The split estimate landed within one token for
90.6% of those. For the other 9,554, it landed within 5% in 80.1%
of cases. Eight families reached 5% weighted error on the natural
sentences and seven did so on the stress test. Kimi had the largest
error, about 8.1% on both.

### Which patterns need special care?

The periodicity check fired on 1,765 stress inputs. Splitting
1,480 of them produced 4,440 pieces. Only one natural input
triggered the periodicity check and none needed splitting.

| Inserted pattern | Texts | Split | Balanced | Original route | Price runs separately |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dashes | 299 | 179 | 5.79% | 41.58% | 8.54% |
| Equals signs | 295 | 178 | 6.18% | 42.98% | 7.97% |
| Spaces | 283 | 170 | 5.64% | 26.68% | 6.75% |
| Mixed formatting | 299 | 0 | 6.51% | 6.93% | 6.55% |
| Letter | 298 | 179 | 7.69% | 9.21% | 5.45% |
| Digit | 294 | 176 | 3.32% | 5.39% | 3.13% |
| Chinese full stops | 298 | 298 | 11.36% | 11.63% | 3.75% |
| Han character | 300 | 300 | 6.73% | 3.86% | 3.59% |

Repeated Han characters and Chinese punctuation reach the 12-byte
threshold in four characters. Four or eight ASCII characters are
too short. Ordinary Balanced still wins on several ASCII patterns.
For all these methods even exact costs of fragments would miss
merges that cross a cut.

## Runtime cost

Time and CPU energy are medians across four representative families
on an Apple M5 Max. Time is in nanoseconds per call. Energy is
estimated CPU joules per million calls. The preceding accuracy results
cover all 19 families.

| Method | Natural ns | Natural CPU J | With insertions ns | With insertions CPU J |
| --- | ---: | ---: | ---: | ---: |
| Selective | 42 | 0.31 | 56 | 0.42 |
| Balanced | 46 | 0.34 | 76 | 0.56 |
| Original Routed Balanced | 55 | 0.39 | 106 | 0.72 |
| Price runs separately | 63 | 0.44 | 137 | 0.98 |
| Same result with cached costs | 54 | 0.39 | 138 | 0.97 |
| Selective with script checks | 55 | 0.40 | 137 | 0.97 |
| Regular Tocolo | 1,664 | 10.47 | 3,040 | 19.29 |

Selective with script checks was 22.1× as fast as regular Tocolo on
everyday inputs. It took 240 ns and 1.71 CPU joules per million,
up from 191 ns and 1.43 joules for ordinary Selective. It was
at least 10× as fast as regular Tocolo for all four families
on both of the new short tests, but only two families met the accuracy
goal on natural sentences and one on stress inputs. On long Chinese
contexts the method spent three times as long as ordinary Selective
to reduce weighted error by about 0.38 percentage points. That extra
cost is specific to the selected script and input mix.

The cached and ordinary split implementations gave identical counts.
Use the cached variant if applying this rule to short natural
sentences. On the constructed stress test, splitting the input and
pricing the pieces dominated any advantage from caching.

## A useful failure

In the [routing study](policies.md), the character-based estimate
reduced average error and increased the largest overestimates.
A 101-byte question included 22 Han characters, 13 consecutive spaces,
21 consecutive dashes and a question mark. For Gemma 4 the character
route returned 46 tokens. The exact count was 20 and the ordinary
Balanced estimate was 21.

Han characters made up 65% of the **bytes** and just 39% of the
**characters**. The selector admitted the string because at least
half its bytes were Han and most of its initial probes hit ideographs.
The model discounts some adjacent Han pairs, but charges a flat rate
for each ASCII punctuation mark. Long runs of formatting can cost
very few tokens.

We kept the original results and all previous methods. We used the
failure to design the following checks. The entire earlier test is
now validation for them.

Every new rule returned **21** on that example. Requiring more Han
coverage excluded just 11 of the original 2,180 selected inputs.
Among 169,484 everyday counts of 20 or more tokens, that alone
reduced misses above 50% from 16 to two and the maximum from 130%
to 55%. Separating runs cut the number above 10% from 4,117 to
4,095. Average error changed very little, from 1.665% to 1.663%.

The Selective variant with script checks averaged 2.13% on everyday
inputs, 2.02% on the long Chinese contexts and 2.43% on intact
documents. It reached the 5% accuracy target in every family on all
ten earlier validation sets. The two independent sets above show
the limits of that result.

## Four ways to reduce this risk

These are [private Rust experiments](../lab/guard.rs) using only
the existing parameters. They change routing for texts up to
2,048 bytes in Fast and 4,096 in the more detailed mode. Above
each cutoff the earlier routed count is unchanged.

1. **Coverage** tightens the eligibility rule from one half to
   three quarters of UTF-8 bytes occupied by Han characters. This
   takes one comparison on values the character scan already knows.
2. **Check for disagreement** asks the byte-pair scorer for a second
   estimate when a short input qualifies for the original character
   route. If the counts differ by more than two tokens plus one
   eighth of the byte estimate rounded down, use the detailed byte
   score.
3. **Fall back on periodic bytes** adds a check to the higher
   coverage rule. If the text looks like it contains repeated
   material, use the byte estimate for the entire text.
4. **Price runs separately** follows the same rule but first checks
   for uninterrupted runs of a single Unicode scalar occupying at
   least 12 bytes. It prices each such run with the existing repeated
   character rules where applicable, and the surrounding pieces
   with the byte estimator. This permits several different runs in
   one text. Cutting a piece can lose a token merge across the cut.

The last two methods inspect the first, middle and last byte
of eligible lengths. If all three are ASCII they skip the periodic
check. This cheaply bypasses ordinary ASCII text but can miss
mixed strings. Otherwise, they load eight bytes every four bytes.
The halves match on a period of one, two or four bytes. A second
comparison checks a period of three. Any continuous 12-byte stretch
with those periods includes a complete aligned eight-byte probe.
The probe can also fire on shorter patterns. True scalar boundaries
are checked before splitting. No new buffer or token list is allocated.

We also tested **Selective with script checks**. It keeps the
repeated-run and high-coverage character paths. Other requests
use [Selective](policies.md), which spends less time on corrections.
This route changes the ordinary fallback on long text too.

## Test design

We reserved [previously unused source rows](../lab/guard_inputs.py)
of [XNLI](https://huggingface.co/datasets/facebook/xnli) in `137d11b`.
Chinese premises and hypotheses from one set of rows supplied
2,022 natural sentences. A disjoint set supplied 2,366 stress
inputs, each with one insertion halfway through its premise.
Insertions use 4, 8, 16, 32 or 64 characters of spaces, dashes,
equals signs, mixed ASCII formatting, letters, digits, Chinese
full stops or a repeated ideograph. We dropped 672 blank or
duplicate examples. None of the new texts exceeded 415 bytes.

Independent local tokenizer counts agreed with regular Tocolo on
all 83,372 combinations. The accuracy summaries average per-family
weighted absolute error across 19 tokenizers. The paired bootstrap
resamples each source row with all of its fields and keeps the
format groups separate. The natural and constructed groups are
reported independently. Stress results describe the inserted
patterns. Their frequencies have no implied meaning for production.

The [audit](../lab/guard_report.py) compares every unchanged control
on the earlier inputs with its original values. The periodicity
test uses literal byte slices in Python. A separate grouping of
Unicode scalars identifies the pieces. The original worker prices
the pieces and the audit checks the sum. Both the character loop
and the faster cached variant must return the same counts.

[Aggregate results](guard.json) · [Reproduction](../lab/POLICY.md#check-repeated-separators-after-the-policy-study)
