# Choosing one challenger before the final test

Use [the 14-way cost trial](CHALLENGE.md) as the direct comparison.
The smaller [screen](PACKET.md) is a separate experiment with the
earlier weights. The [correction prior](CORRECTIONS.md) gave mixed
results at fixed cost. Keep the fixed passage fit in every two-lookup
challenger, including the variants which skip some corrections.

1. Apply the original speed and accuracy aims to the 14-way trial.
   Require median first-pass time at most 85% of the original on
   search, and at most 105% on coding. Use medians of paired ratios
   on each workload. Require at least 20% lower weighted error and
   p99 on **each** of prior search and validation. Require a smaller
   mean absolute error in tokens in the worst 1% on each. Show separate
   diagnostics for all other changes, especially largest shortfalls,
   absolute misses of 512 or more and the two coding sets.
2. Rank the methods meeting the aims. For transparency use a geometric
   mean of relative costs. Give time and error equal weight and give
   energy a smaller weight. The illustrative exponents are 3/8 for
   time, 3/8 for error and 2/8 for the process energy estimate. These
   are engineering preferences, not a measured user utility. Also
   show equal time and accuracy weights with energy removed. Keep the
   actual costs and errors next to any ranking.
3. Time and energy each use the geometric mean of coding and search
   ratios. Error uses equal geometric weight for earlier coding,
   earlier search and validation. In each, use weighted absolute
   error, p99 and mean absolute token error of the worst 1%. Give the
   actual result and [median over 16 placements](POSITIONS.md) equal
   weight. The single-lookup methods failed the accuracy aims before
   latency testing and lack the perturbation test. Keep their costs
   visible and leave their combined scores blank.
4. If no method meets all aims, label the outcome a miss. Consider
   weights alone and use the best score among candidates meeting the
   speed aims and improving both search error measures. If even that
   fails, confirm the lowest combined score for research and describe
   what it missed. Do not relax the original aims or treat this rule
   as a release decision.

Record the selected fit, sampler, split hashes and scores before
opening any test references. Use [the confirmation plan](HEAD_TO_HEAD.md)
to check real fresh cost, error and append behavior. Retain the same
threshold, coefficients and positions even on a negative result.
