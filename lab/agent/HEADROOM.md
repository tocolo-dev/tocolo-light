# Should a budget check run the estimator every turn?

Take the last accepted request as given, including its exact **raw**
count for this tokenizer. The application is deciding whether it needs
to verify one new candidate. It can get the next true count after the
committed turn. We have already inspected these data. Use both formats
of both coding and both search panels from the [feedback replay](FEEDBACK.md).
All 19 profiles count separately. Do not train or retune the tables.
This is exploratory, outside the library.

## Rules

Call the exact counter if remaining tokens H are below a threshold T.
For each replay the previous request must have fit. Assume a complete
turn arrives as one UTF-8 string of N bytes. No edited or missing
history. Start a new stream for **each** candidate with the real prior
count and only the last three bytes and length of the prefix read by
`resume`. Let E be the new total minus that count. This discards any
fractional residue from earlier estimates. Check against the continuing
stream at every turn. Reuse the same family packs and Rust stream.

1. Compare H with N, ceil(N/2) and ceil(N/4). These checks need only
   the length and previous count. None is a universal token bound.
2. Compare H with E, or reserve 5% or 10% of H by comparing it with
   ceil(100 E / 95) or ceil(100 E / 90).
3. Repeat the earlier 1% reserve on the **whole** budget. This asks
   whether the prior count plus E exceeds 99% of that budget.
4. Use N first. If H is at least N, skip both counters. Otherwise
   try Light with 10% reserved and call the full counter only if
   that fails. This is the primary comparison against N alone.
   Also try the cheaper ceil(N/2) screen ahead of the same estimator.
   Score all E offline to check the rules. Only charge a Light call
   when its answer would be needed.

## Two ways to measure the tradeoff

Use the [four budget limits](risk.py) of 16,384 through 131,072.
Count calls, payload bytes sent to both counters and oversize
requests mistakenly accepted. Charge the new text to Light and the
entire growing request to a stateless exact fallback. A maintained
full exact stream can instead count every update directly. Keep this
case separate. Call the primary screen useful in this replay if it
removes at least half of the exact calls on each of coding and search
without introducing a missed crossing on either. Counts are correlated
across turns, limits, formats and profiles. Do not infer latency or
joules from bytes.

Also consider every possible integer H ≥ 0 for each addition, to avoid
a false sense of safety when few requests land near one of four limits.
If the true increase is D, the number of values of H that produce an
unsafe acceptance is max(D − T, 0). The number that lead to an exact
check even though the request would fit is max(T − D, 0). Report both
widths and how many additions have an unsafe interval. The width of an
unsafe interval is also the largest possible excess over a budget on
that addition. These are counts of possible headroom values, not odds
of a production overflow. Even zero observed errors cannot justify
enforcing a hard limit with a heuristic.
