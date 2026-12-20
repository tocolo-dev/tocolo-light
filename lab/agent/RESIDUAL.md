# Can the stream skip some four-byte lookups?

## Development

Pair128 scores a pair with a base value plus a signed adjustment for
the four-byte context. Some of the latency may come from computing and
reading this second address. Preserve the first lookup everywhere.
Skip the second at selected positions, using the absolute index of
the pair since the start of the request. A different split must yield
the same count. Keep the existing three-byte repair at every join.

The [first panel](issues.json) is development data. Also use complete
scans of all the longer inputs from [draw seven](../cache/STANDALONE.md)
and [draw eight](../cache/BALANCE.md), a total of 3,354 texts on
19 profiles. This measures error of the unthinned stream starting at
zero. It omits the one-shot short, run and sampling paths.

[The first screen](results/residuals.csv) changes the frequency, weight
and phase of the adjustment. Using a correction only on one pair in
four with triple weight looked good on the coding additions, with 3.02%
pooled WAPE. It missed the 5% target on **95 of 152** earlier long-input
comparisons. Doubling every other adjustment instead missed once.

[The second screen](results/residual_fit.csv) uses only [calibration
windows](residual_fit.py) to fold the expected correction into the base.
For each pair, average the signed adjustments observed in the training
windows. Use either that value or an additional fit to approximate the
sum of adjustments in each calibration group. The fit uses no evaluation
text or labels.

Let B be the first score, D the signed adjustment, M the fitted value
and g the weight on a retained adjustment. Skipped pairs use B + M.
Selected pairs use B + (1 − g) M + g D. Two 64 KiB tables give the
two different base values, plus the unchanged 64 KiB adjustments.
The shared version uses B + (1 − g / period) M for all pairs, saving
one table but retaining the same average over phases. The first and
second tables are addressed directly by two bytes of input. Round all
base scores to whole 1/64 token units and saturate to the stored range.
The closest two-table variant missed the 5% target once, by 0.053 points.

**Three out of four** needs no new fit. Each 64-bit load has room
for four adjacent base pairs and the first three corrections. The fourth
would require two bytes from the next word. Omit only that correction.
Multiply the adjustment table by 4/3 offline, round to the nearest
integer and clamp to signed eight bits. Keep the original pair table.
This passed all 152 development comparisons, with 2.86% mean WAPE
across them versus 2.73% for the original full scan. Underestimates of
over 10% increased from 188 to 292 out of 63,726. Development WAPE on
the coding additions was 2.95% versus 2.89% for the original stream.

## Confirmation protocol

[Reserve 128 additional coding issues](reserve.json), positions 129–256
in the existing second-shard draw. Check disjoint issue IDs and final
texts across all three panels. Keep identical rules for initial length,
eight successive turns, known prefix once, no reanchoring and the five
model profiles. Check full Tocolo, its exact stream, and all Hugging Face
1.0 ID sequences before using results. Do not tune on these new labels.
Use the four distinct references if the same Qwen duplication holds.
Compare the [Rust loop](sparse.rs) against independent integer calculations
and repeat the 64-way UTF-8 split check for each new method.

| ID | Fraction of corrections | Multiplier | Base table policy |
|---|---:|---:|---|
| rolling | all | 1 | Original Rust stream |
| three | 3/4 | 4/3, rounded offline | Original |
| none_two_2 | 1/2 | 2 | Original |
| mean_two_2 | 1/2 | 2 | Conditional means, two tables |
| none_four_3 | 1/4 | 3 | Original |
| none_four_4 | 1/4 | 4 | Original |
| groups_shared_4_3 | 1/4 | 3 | Group fit, one table |

The primary candidate is **three**. Others are diagnostic, including
negative controls. Require 5% or better weighted error on added tokens
and 10× speed over the exact Tocolo stream on every profile. Also require
no more than 0.25 percentage points of additional undercounts beyond 10%
on additions pooled by distinct reference, at least 10% saved median time
per update versus rolling across five profiles, wins in at least four
profiles and no increase in median relative process energy. Evaluate all
criteria together. Preserve the simpler original if these conditions fail.

Time the first 32 reserved issues per profile, 256 interleaved updates per
rotation, 11 rotations per profile. Use first passes in individual fresh
processes with the same four-thread pool, 70 ms spacing, startup exclusion
and host checks as the [linked comparison](LINKED.md). Report medians
across rotations within a profile. The speed comparison concerns a
complete turn after initialization. All sparse estimates use the same known
count as the original rolling stream. Include the existing Light v3 stream,
exact Tocolo stream, standalone Tokenizers 1.0 additions and bytes divided
by four. Verify all timed counts against the prerecorded predictions.
