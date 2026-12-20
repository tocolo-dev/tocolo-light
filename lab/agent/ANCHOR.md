# Can the caller leave out the model name?

An exact count supplied for an unchanged prefix may carry information
about the caller's tokenizer. Evaluate whether one such number is enough
to estimate the next four changes, with no model ID and no fresh counts.
Do not infer a reliable raw count from a bill, the number of cached
tokens or tokenized text with different wrappers.

## Development and inputs

The first eight groups now count as development data. On the eighth
set, with no tokenizer or count, Gemma and Llama imply a lower bound
of 8.13% on the worse of the two growth errors for any shared answer
on JSON and 9.24% for literal messages. This follows from the triangle
inequality for the two vectors of true changes. If either the profile
or its correct starting count is known, the premise changes.

A pilot on that set used the existing JSON or literal predictions
without changing any weights. Rescaling one GPT estimate by a known
prefix count missed the 5% growth goal on Gemma and both Qwen
profiles. Rescaling a mixture of half GPT, a quarter Gemma and a
quarter Qwen 4 appeared more promising. We explored convex mixtures
in five-percentage-point increments. Simpler equal weighting of
the three is another possibility. Choosing the closest of the three
prefix estimates and reusing just that pack was also promising.
This is exploratory evidence. The actual shared score tables will
be rounded once at preparation time.

Use all remaining issues in the last raw shard with at least 16 KiB
of original JSON history before four additions. Exclude all 1,024
previous test and 1,166 training issue IDs, and exact training matches
in the four additions in either serialization. The [input-only
inventory](anchor_cases.py) gives 93 new issues, including 66 with
at least 32 KiB and 15 with at least 64 KiB. Use all of them, with
two views of each, as in [the eighth study](PROSPECT.md). The 19
profiles with independent references in the original Light evaluation
are eligible. Check independently counted raw boundaries against the
pinned full Tocolo library. Report any disagreement and its scope.

## Methods and decision

* For each episode give the estimator only the UTF-8 and the raw
  reference count C of the first request. No new counts are supplied.
* Average the unsigned base scores and signed adjustments of the
  GPT, GPT, Gemma and Qwen 4 `all4-1` packs in that order. Round
  to the nearest integer with ties to even. The resulting two
  64 KiB arrays are private and carry no tokenizer name.
* Primary method **scaled**. Estimate the prefix once with the
  shared pair tables and ordinary sampler. Set a fixed-point scale to
  C divided by this estimate E. Round to 24 fractional bits and
  cap the scale at two. Start a stream from E, then return C plus
  the rounded product of the scale and cumulative estimated change.
  Never round each addition separately. Limit the final answer to
  the range from one to the byte count for nonempty strings.
  Check full scanning from empty as a slower initialization.
* Secondary method **nearest**. With the separate GPT, Gemma and
  Qwen 4 packs, choose the sampled prefix estimate closest to C by
  absolute distance, breaking ties in that order. Resume that table
  at C without scaling. Also test scaling it using the same rule.
  Charge all three initial samples in any timing.
* Include the simpler known-prefix bytes-per-token ratio and bytes
  divided by four. Include the common table without scaling and the
  matching `all4-1` table where available. Report a diagnostic with
  500 extra tokens in the supplied count to show sensitivity to
  unrelated overhead. Evaluate changes, cancelling the added offset.
* Require at most 5% growth WAPE on **every** profile in both
  formats to suggest a shared default. Inspect the original five
  profiles separately, then the other fourteen. Report absolute
  misses, large percentage undercounts, final totals and the strongest
  pairwise lower bound without any prefix information. Do not combine
  the two formats as independent observations or use a favorable
  pooled result to cover a failure. Score each profile separately,
  including ones with identical reference counts.
* Keep this in the lab. The main measurements concern explicitly
  selected packs. A known exact prefix is useful for this experiment
  even though in practice its availability can also make the full
  exact stream preferable.
