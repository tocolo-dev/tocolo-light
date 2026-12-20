# Can the same Pair128 loop learn from tool output?

## Development and data separation

After the first four sets, the main failure mode for a long history
was systematic error on specific output. Gemma 4 underestimated new
tokens by 3.11% overall, even though the earlier Light v3 stream could
measure this workload with 1.44% absolute weighted error. Can we
improve the values in the same two lookup tables?

Keep the first four panels as development comparisons. No fitting uses
these requests or their labels. [Hold out](adapt_inputs.json) the final
raw shard of the same OpenHands corpus. Exclude the first 512 issue IDs.
Of 187 eligible issues with 32 updates after at least 65,536 bytes,
choose 128 by deterministic hash order. Remove these issues and choose
another 128 with eight updates and the same prefix requirement. Check
distinct issue IDs and final text across all six panels.

[Build a calibration set](adapt_inputs.py) from the first two shards.
Exclude all 768 evaluation issues and any exact duplicate of a measured
addition. Retain up to 48 unique complete additions per remaining issue,
between 128 and 65,536 bytes each. Omit the first prompt in every
trajectory. This yields 14,173 additions from 1,166 other issues and
35,340,178 bytes. The training text shares applications and serializers
with the test text. We want to measure transfer to new issues in this
setting. A different agent, tool schema or language may behave differently.

## Integer fit

The [labels](adapt_labels.json) count each calibration addition
independently with the original reference encoders. During evaluation,
we always take the difference between two full exact requests.

The [offline Rust optimizer](adapt_fit.rs) starts from the original
128 KiB pack. Estimate each addition after a closing quote, right brace
and newline. Use both even and odd length prefixes. Subtract the previous
terminal pair before adding the new scores. This gives 28,346 rows and
24,279,680 nonzero cell counts. A second implementation checks all
141,730 starting residuals. The five outputs are fit separately while
sharing the same input features.

Minimize the sum of squared errors in units of 1/64 of a token, divided
by the larger of 512 and the addition's length in bytes, plus a penalty
on squared changes to the original scores. Make 12 alternating coordinate
sweeps or stop earlier if no cell changes. Choose the nearest integer
minimizer, allowing at most 16 units of movement. The stored bytes have
the original ranges. The same code loads the same number of scores from
the same addresses at runtime. No extra classifier, content detection
or fitting runs during counting.

[Test 18 fits](results/adapt_summary.csv) for base scores only, four-byte
corrections only, or both. Use penalties 0.25, 1, 4, 16, 64 and 256.
For a [second pass](results/mix_summary.csv), add all 59,373 examples
of 256 bytes or more from the original calibration splits. Reconstruct
the 30,089,939 bytes from the original training windows and keep the
training labels. The additional labels help on average but increase
large underestimates on non-agent data.

Try [16 further fits](results/prior_summary.csv) changing only the target
for those 59,373 examples. Let T be the true count and E the unrounded
original predicted change averaged over both alignments. Use E, the
midpoint of E and T, the larger of T and that midpoint, or E clamped to
the interval from T through 1.025 T. Round these training targets and
bound them to 1 through the number of bytes. The last rule uses rounded
endpoints. Apply no such adjustment to agent labels. Coefficients are
still fit to the original raw scores on both alignments. Every fit checks
that the penalized training objective is no worse than at the start.

## Choice before opening either new panel

Compare full scans of the four prior agent sets and the eight long
text groups from [draw seven](../cache/STANDALONE.md) and
[draw eight](../cache/BALANCE.md). These figures use **no sampling**.
Each of the four distinct reference profiles contributes once. The
agent error divides total absolute errors by true tokens. For other
texts average the 32 group and profile WAPEs equally. The last column
counts underestimates over 10% out of 13,416 requests.

| Development fit | Addition WAPE | Final scan WAPE | Other mean WAPE | Other under by >10% |
|---|---:|---:|---:|---:|
| Original | 2.96% | 2.06% | 2.83% | 50 |
| Agent labels only, penalty 1 | 1.33% | 0.49% | 2.73% | 75 |
| Mixed labels, penalty 1 | 1.29% | 0.46% | 2.60% | 105 |
| Midpoint, penalty 0.25 | 1.25% | 0.45% | 2.68% | 75 |
| **Midpoint floored at T, penalty 4** | **1.38%** | **0.49%** | **2.79%** | **46** |

Keep the last row as the primary candidate (`balanced`, `floor-all-4`).
It improves addition accuracy while keeping both aggregate diagnostics
on other long inputs at least as good as the original. This can hide
profile regressions. In particular GPT-5.5 has 22 large underestimates
on other texts versus 18 before. Keep the original, agent-only
(`all-1`) and midpoint (`blend-all-0.25`) packs as comparisons.
These internal labels are local to this experiment. They do not change
the public Light modes.

## Sampling and validation plan

The [development grid](results/adapt_budget.csv) uses the selected
pack on the four previous sets. Test the existing variable sampling
budget and fixed payloads. At 512 bytes the best mean WAPE exceeded
5% on both tasks. At 1 KiB it fell below 5% but produced many more
large errors. Keep the [same staggered windows](CONFIRM.md) and compare
the following fixed candidates.

| Task | ID | Payload and window | Development WAPE | Undercounts over 10% |
|---|---|---|---:|---:|
| Whole | fixed1 | 1 KiB in 16 B windows | 4.47% | 57 / 2,048 |
| Whole | fixed2 | 2 KiB in 32 B windows | 3.44% | 7 / 2,048 |
| Whole | fixed4 | 4 KiB in 32 B windows | 2.30% | 0 / 2,048 |
| Addition | cap1 | 1 KiB in 32 B windows | 3.65% | 158 / 16,384 |
| Addition | cap2 | 2 KiB in 64 B windows | 2.45% | 28 / 16,384 |
| Addition | cap4 | 4 KiB in 16 B windows | 1.80% | 5 / 16,384 |

The two primary speed alternatives are `fixed2` and `cap2`. Keep full
coverage for the actual streaming API. Windows sampling entire messages
can move if an application changes how it splits text. Use the original
variable budget for the one-shot calibration comparison and for estimated
prefixes. The known prefix is the only exact count available to a seeded
estimator. Apply no correction based on the prefix and never refresh it.
Charge its construction separately in the episode comparison.

### Two prospective tests

Freeze the [four sets of table hashes](adapt_packs.json) before opening
either set of final-shard counts. The 32-update set is primary. The
eight-update set checks replication at the original horizon. Keep the
earlier reference calculation, five profiles, per-turn sequence checks
against Tokenizers 1.0, full Tocolo controls and distinct-reference
pooling. Check the two Qwen profiles still share the same reference
labels and IDs. Require agreement with independent integer arithmetic
at each turn for all rolling methods and at final requests for the
one-shot samplers. Check 64-way UTF-8 splitting for the full rolling
candidate. Report growth, drift after 8, 16, 24 and 32 updates where
available, median and tail errors, and the previous budget diagnostics.
Compute paired 95% intervals as in [the issue analysis](intervals.py).

For the selected table, require at least 25% lower pooled addition WAPE
than the original rolling table and a paired interval excluding zero
on both sets. Require no degradation on either set in pooled WAPE of
the final request with the original variable sampler. Limit any increase
in the rate of new messages underestimated by more than 10% to 0.25
percentage points. Keep individual error rates, signed bias, counts of
shortfalls of 512 tokens or more and largest misses visible. Never
assume transfer to other text domains on this basis.

Time the first 32 issues from the longer set with 11 fresh-process
rotations per profile and operation and 70 ms between methods. Keep
observed CPU and build thresholds unchanged. Compare full-Tocolo
counts for new requests and its exact stream for additions. Measure
both settings with an initialized counter, including the exact seed
cost for methods requiring it in the from-scratch episode comparison.
Require 10× speed and at most 5% WAPE on each profile. Treat a change
of table as cost neutral only within 10% median relative time and
estimated process energy on each task. Require at least 20% median
time saved and no increase in median process energy for a fixed sample
compared with the selected full stream or variable sampler. For these
options also require undercounts beyond 10% on fewer than 1% of pooled
cases per set. Compare time and energy separately. Do not promote
a development choice that fails the relevant tests.
