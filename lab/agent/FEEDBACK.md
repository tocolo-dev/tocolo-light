# Can earlier prompt counts improve the next estimate?

An application may know a total for the previous prompt and an earlier
one in the same history. Use **only past** observations to estimate a
new addition. Keep this diagnostic outside the public estimator.
We have seen these panels before. This is an exploratory replay.

## Rule

Keep the first estimated and reported counts. After a completed turn,
let X be estimated growth from that origin, Y the reported growth.
Use (Y + 1024) / (X + 1024) to rescale the next **change** in the
running estimator. The 1,024-token prior gives the original estimate
more influence early. Use fixed-point rounding with 24 fractional bits.
Clamp the multiplier between 7/8 and 9/8 for the rolling estimator.
Allow 1/2 through 2 for bytes divided by four, which has much larger
bias. Reset to one if X or Y is nonpositive. The first update always
uses one. There is no scan of the prefix to compute the multiplier.

Use all 19 profiles on the [128 coding histories](FAMILIES.md),
the [93 shorter histories](ANCHOR.md), the [128 search histories](SEARCH.md)
and the [second 128 search histories](TAIL.md). Score compact JSON and
literal text separately. Use the same `all4-1` coefficients throughout.
On the coding and second search panels also check `w1-b1`, the table
with additional training text. Report bytes ÷ 4 with and without
feedback. Verify every Rust prediction against independent integer
arithmetic. Keep the original starting state of each rolling estimator.

## What information was available?

* As a baseline, ignore feedback entirely.
* Observe completed counts after each turn, or observe only after
  the first two turns and then freeze the gain. Include a version
  with no prior and the same caps. Check that a fixed addition of
  500 tokens to all reported counts cancels exactly.
* Stress the standard method with a 32-token overhead per turn and
  with a one-time increase of 500 tokens starting after turn two.
  The target always remains actual growth of the raw text. These
  diagnostics test contamination by unrelated work in the reported
  number. They do not model the overhead of a particular service.

Measure WAPE of individual additions including the first, additions
after the second, and cumulative estimated growth. Also report large
undercounts and bias. Use 10,000 paired percentile resamples by
question or issue with all profiles together. Call feedback broadly
useful only if it reduces growth WAPE by at least 10% on each search
set in each format and increases it by at most 0.10 percentage points
on either coding set. Report effects on overflows separately if the
correction helps. Do not infer any latency gain from the accuracy test.
