# Can we remove the extra arithmetic from grouped reads?

[Copying sampled blocks](STAGED.md) cut real request time, but required
roughly 11% more instructions on sampled inputs. On the closely spaced
controls it used 8.5% more estimated process energy. Keep the previous
scorer as the reference and test a new implementation. Make no change
to sample spacing, budgets, payloads, group size, gating thresholds,
weights, features, defaults, bindings or the rolling scorer.

## Fixed design

* Keep 16 blocks and the same 16 scores per block. Each score takes four
  bytes beginning one byte past the start of its two-byte lane. Pack
  the eight overlapping pairs of keys into a span of 36 bytes, starting
  at byte one. The first key in each word then needs no initial shift.
* Left-align the fixed-point sample coordinate before multiplication.
  All block counts are powers of two, at most 512. The original formula
  gets the high bits of a product using a variable shift. Reading the
  high half of the rescaled product gives exactly the same quotient.
  Use portable integer Rust. Verify all positions against the original
  formula for small and large slack values, including the usize limit.
* Limit this code to Pair128's sampled path. Reuse the original byte
  score formula. Preserve the direct scalar test for the complete
  estimator and both sides of sample and budget boundaries.

## Matched test

Use the linked old crate at `b5f41be` and the updated Rust crate with the
existing [measurement worker](staging.rs), 19 locked packs and the same
four timed profiles. Repeat the size controls of [STAGED.md](STAGED.md),
including the hard 72 KiB case. Use new full requests for this test.
Take coding JSON histories 64–95, search JSON histories 96–127 and
literal search histories 64–95 on the **first** search panel. These
are zero-based positions. Earlier length cuts can overlap these search
histories. This is evidence about cost, not new accuracy data.

Use 16 alternating rotations per profile and panel, or 896 in all, with
the same process isolation, 70 ms spacing and host checks. Check the
output on every timed traversal. Use the same ranking and thresholds
as [the previous linked test](STAGED.md#decision), including the
5% time and energy allowance. Require parity on all 19 profiles.
Additionally, to test the proposed explanation, require a reduction
in the median paired instruction ratio on the 36 sampled length
comparisons relative to the previous study. Report the same quiet
sensitivity analysis, whether the results change with launch order
and any slower panels. Do not change the estimated counts. If the
tests fail, keep the old loop.
