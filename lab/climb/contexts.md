# Long-context follow-up

The earlier short-text study changed neither Five's long-input result nor the fact that three of 19 profiles exceeded 5% weighted error on the first document panel. The first two document panels are development data. This follow-up is independent of the first three draws. It has no training step. Record the [sample manifest](context_inputs.json) and these choices before acquiring labels. Keep every resulting row even where a source has few eligible documents.

## Primary question

For text larger than 4 KiB, does **v3 Selective** reduce weighted error relative to Segmented while still meeting the 10× speed goal? The cutoff is the smallest existing v3 sampling budget. Use each counter unchanged. For this panel Segmented is equivalent to Five. Do not select a threshold based on the results.

Use previously unselected source IDs from the 11 collections in the original LongBench document diagnostic. They differ from the five LongBench sources in the second draw. Keep whole UTF-8 contexts over 4 KiB through 128 KiB. Apply the same normalization and fragment overlap screen as before against all three earlier draws and earlier exclusions. Take up to 16 per source in seeded order, and shuffle. The sources do not have equal sizes after exclusions.

## Secondary comparisons

- Try Segmented on 128-byte windows with a repeatable offset within each stratum. Trim each end to a UTF-8 boundary. The payload budget matches the previous 4, 8 and 16 KiB tiers. Scale by the observed byte density. In a second version, estimate artificial boundary cost as the sum on the two halves less the count on the window and subtract it before scaling. A constant boundary effect is only a hypothesis. The correction may be noisy or biased.
- Include full Tocolo with its default sample settings and separately with eight 128-byte windows. Count exact fallbacks. Keep full exact counting as the latency baseline and validate it against independent reference counts. Include v3 Balanced, full-scan v3, Universal and both divide-by-four rules.
- Measure across the 19 non-proxy profiles, with 4,000 paired document bootstrap draws, source breakdowns, large misses and per-profile errors. Time four profiles over the same shuffled batch with the same CPU-load gates. Report time, estimated task energy and whether each model and method meets both goals. Keep the input set, windows and estimator weights fixed. Use new documents for any subsequent model selection.
