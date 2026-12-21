# Do fewer checks also cost less?

The [remaining space experiment](HEADROOM.md) used a known raw count
at each previous request. The two-stage rule saved over half of the
full checks compared with using only byte length. Measure whether that
is enough to help an application. The output of this particular task is
only **yes or no**. A count, a reliable warning and a rough preview
are different products.

## Decisions to time

Use the same five timed profiles as [the first study](README.md#timing).
For compact JSON, take all eligible turns in the [eighth coding panel](PROSPECT.md)
with a limit of 32,768 and [first web panel](SEARCH.md) with 65,536.
Select those two limits because they exercise the length rule on
both sides of a decision, including hundreds of actual crossings
across the original 19 profiles. We saw the aggregate decision counts
before choosing these workloads. Exclude histories already over the
limit. Stop after the first actual crossing in a history. Check that
the reference histories are strictly increasing. Interleave the first
candidate for each history, then the second and so on. Do not count
earlier budgets or repeat the final candidate to bulk up the timing.

For H tokens remaining after the known prefix, N additional bytes,
and E = the Pair128 change from a fresh seed, use 11 methods.

| Method | Work |
|---|---|
| fits | Full Tocolo `fits` on each resulting whole string |
| stream | Compare the maintained full Tocolo stream with the limit |
| bytes | Call full `fits` when N > H |
| half | Call full `fits` when N > 2H |
| quarter | Call full `fits` when N > 4H |
| fresh | Call full `fits` when E > H |
| reserve10 | Call full `fits` when 10E > 9H |
| combined | Call Light only if N > H, then full `fits` when 10E > 9H |
| add | Test `fits` only on the addition with budget H |
| bytes_add | Use `add` only if N > H |
| combined_add | Use `add` in place of full `fits` in `combined` |

If the rule skips both the exact and additive checks it predicts a
fit. Independently verify every path, including the choice of whether to
run Light or either kind of `fits`. Check the addition-only answers using
separate encodings of the new text. Tokenizing pieces separately may
change tokens at a join. Test these assumptions even on additions where
a different count would yield the same decision. Keep an exact stream
as the alternative designed for an append-only workload. Give it the
benefit of a precomputed prefix and report the preparation cost on
its own. All other methods can use the last reported count, so a caller
must have it before each decision. Exclude network or API time.

Use 11 rotations so that each method runs once in each position.
Follow the [same CPU and energy protocol](README.md#timing).
Use a new process per method and one traversal. All methods can
use a four-worker pool. Allocate result space and build strings before
the clock. Do not subtract the energy floor. Require the combined
policy to beat both `bytes` and `stream` on time and energy on every
profile and workload, with no observed missed crossings, before calling
it a general improvement for this task. Evaluate the shortcut using
additions against its own simpler baseline too. Even a pass earns
no safety guarantee.

## Could we use a fixed sample for large requests?

The [fixed 2 and 4 KiB variants](bounded.rs) ran faster than the
variable sample in the prospective timing panel. Check how well each
generalizes across the **final** requests in all four panels from the
[feedback replay](FEEDBACK.md). Repeat both formats for all 19 profiles.
Use the same existing Rust code as the timing worker, with the
`all4-1` packs. Check the default sampler against the existing results
for every request. Check the two small samples against earlier runs
on the five coding profiles where available. Include 1 KiB as a
diagnostic. Keep the default unless a smaller sample achieves ≤5%
weighted error on every profile and format, fewer than 1% undercounts
over 10% on each panel and format and at least 20% median time saved
on the existing timed panel with no increase in median energy. Report
the largest shortfalls. This part is a transfer test on earlier
workloads. It adds no new measurements of execution cost.
