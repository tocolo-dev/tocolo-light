# Did the same individual requests get better?

The [first traversal](HEAD_TO_HEAD.md) measures throughput over 32
distinct histories. The following diagnostics check whether a win
there also helps individual requests. Use the same frozen choice.
Keep all predictions, source texts and traces local. Do not change
the choice or the confirmatory analyses based on these diagnostics.

## Accuracy on all four panels

Pair the old and chosen predictions by question or issue, rendering
and profile. For each of these events, count how many disappear, how
many remain and how many appear for the first time. Check both the
number of comparisons and the number of distinct questions or issues
with at least one such event.

* Absolute relative error over 5% or over 10%.
* Underestimation over 5% or a shortfall of at least 512 tokens.

Track where the old worst 1% of absolute token errors went, and how
bad the new worst 1% had been with the old estimator. Include ties at
the cutoff. Record median and mean absolute token errors for the
same comparisons. Selecting a tail on either method biases the
comparison in favor of its rival. Show both and the full population.

## Time and error on the same individual requests

Use the same 128 requests and four timing profiles as in the first
traversal. Compare old, grouped and chosen Light with full Tocolo,
its standard sampler and Hugging Face Tokenizers. Use the same
workers and settings, one process per method and a separate timer
per request. Verify outputs after the timed sweep in every worker.
Use six balanced rotations for each panel and profile without pressure
and another six with 32 MiB of unrelated reads **before each count**,
outside its timer. Preserve the build, CPU and coverage checks, and
70 ms gaps. Exclude setup. Skip energy for these individual calls
since the unrelated reads dominate the process total.

Take each request's median across the six rotations. Report the median
and 95th percentile of those 32 values for each profile and panel,
wins, and median paired speed ratios. Check the count of individual
comparisons with at least a 10× advantage over full Tocolo **and** at
most 5% absolute relative error. Include the number getting both faster
and at least as accurate as the old Light. These observations share
inputs and come from one host. A per-request median suppresses
scheduling noise. The resulting p95 describes variation across these
requests and cannot predict production latency tails.
