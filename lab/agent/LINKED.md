# Measuring the real Rust checkpoint

Keep the validation panel and alternating sessions from [the original
design](README.md#timing). Measure [the actual dependency](linked.py),
including its unchanged one-shot sampler used to estimate an initial
prefix. Check all three initializations against the original prototype on
both panels before timing. Do not refit, alter the pack or choose a
different sample cap.

How much does the API cost a caller who needs an updated estimate after
every write? Use two write granularities on the same first 32 confirmation
sessions per profile. One is a whole turn. The other divides each turn into
64 writes by Unicode scalar count. Text and initial counts are identical.
Charge prior count acquisition separately. Defer setup and parsing costs
to their own rows. Only the count loop and result capture contribute to
wall time. The 64-piece study measures a live count on every push.
If a caller needs the count only once per message, the whole-turn result
is the relevant comparison.

Compare these paths in fresh processes. Keep all external trials outside
development gates. Use a four-thread pool for the initialized engines,
11 rotations per profile and granularity, and 70 ms between launches.
Keep the same CPU and trace audit. Rank using the median cost per write.
Report the median cost for eight complete turns, including the cost of
obtaining the prefix if needed. Report the exact stream as the baseline.

* A known count, a sampled seed or a scan from the beginning using
  [the linked implementation](../../src/v3/pair128_stream.rs).
* The earlier plain rolling prototype in the confirmation binary, to
  compare two implementations of the same score. Check all values match.
* The exact Tocolo stream and the Light v3 stream. Use their normal
  eager push operations. Both process the history once.
* Standalone exact counts of each piece added to the known prefix using
  Tokenizers 1.0.0 or Tocolo. Add bytes divided by four as a floor.
  These additive counts can disagree with an exact stream.

Before timing, save every intermediate output and verify all turn
boundaries against the replay. Check split, additive pieces by directly
encoding the identical pieces again. Each timed run must reproduce every
saved output, including between turns. For the exact seed cost use
one-shot full Tocolo on the prefix alone. Repeat that measurement at
both write sizes. It is excluded from the per-write comparison.

The primary target remains at least 10× speed over full Tocolo streaming
on each profile and at most 5% weighted error on new tokens **at turn
boundaries**. Do not claim accuracy for intermediate updates using
end-of-turn labels. Report any slowdown of the linked counter versus
the equivalent prototype and energy adjacent to speed.
