# What remains risky near a context limit?

Use the same four locked panels once a single choice has been recorded.
No decision boundary may guide selection or fitting. Evaluate the old
estimate, selected one, sampled Tocolo and the two length baselines.
Keep full Tocolo as the oracle. Count only the supplied raw text.

* Report by panel, including counts of distinct issues or questions
  affected by any miss beyond 5% or 10% across both renderings and
  the 19 profiles. Report absolute shortfalls of 512 tokens separately.
  Also report the 1st, 50th and 99th percentiles of signed relative
  error and the maxima by direction. Preserve paired results for
  an issue, including the worst per-issue shortfall.
* Treat 8,192, 16,384, 32,768, 65,536, 131,072, 262,144 and
  524,288 raw tokens as hypothetical budgets for a block of text.
  They are independent scenarios, not claims about model capacities.
  Count how often the estimates admit over-budget inputs and reject
  valid inputs. A count exactly at budget fits.
* As a separate scenario, check full Tocolo whenever the estimate
  is within 5% of the hypothetical limit (inclusive). Count full
  checks and residual errors per budget. Do not infer wall time by
  multiplying whole-workload medians. Near-boundary requests may
  be unusually expensive. These counts describe this test only. A
  finite sample with zero residual misses offers no future guarantee.
  Use full tokenization for hard limits.
* Include the same diagnostics restricted to reference counts within
  10% of the budget to avoid letting distant estimates mask errors.
  That subset depends on the reference and cannot act as a runtime
  policy. No new fitting, model mapping or estimator mode.
