# Counting a growing agent request

> **Status update.** O(1) `Stream::resume`, the L2-resident `Pair2 + Four64`
> core, `mix24` sampling, and embedded-run protection have been promoted into
> the stable unified [`v3` engine](v3.md) across Rust, the C ABI, and all nine
> language bindings (`examples/append.rs` now uses stable `v3::Estimator::resume`
> directly with no external `.tlp` packs or `experimental` feature). The
> historical study below is preserved for provenance.

For a new history or an edit that invalidates the prefix, see
[the first count of a long request](agent-first-pass.md).

**Keep a running count when the history is unchanged.** On 128 held-out
coding issues, [Pair128 across 19 profiles](#does-one-training-recipe-work-for-19-profiles)
estimated newly added tokens with **1.28% weighted error for JSON and
1.40% for literal messages**. In [the initial four-reference comparison](#one-table-for-both-formats)
on these issues, subtracting two independently sampled totals gave
62.78% and 61.22% error. A running count is useful when deciding how
much of a tool response to keep.

On the [timed subset of long coding histories](#how-fast-are-the-new-scores-on-held-out-issues),
updating with Light took **408–489 ns** versus 10.3–11.7 µs for
the exact stream. When starting empty, the [choice of how to count
the history](#what-if-the-first-count-is-missing) matters more
than shaving a few nanoseconds off an addition.

For a hard limit, check the exact serialized request with the right
tokenizer and include any provider-specific overhead. Use the
[Rust example](#try-a-growing-request-locally) to experiment with
estimates. The studies below follow the development of the tables.
The first study uses the original coefficients.

If only a budget warning is needed, a [preliminary length check](#when-would-an-agent-skip-light-altogether)
skipped both counters on 94% of decisions with a known prior count.
When we [included the cost of rechecking flagged requests](#do-fewer-budget-checks-actually-save-time),
keeping an exact stream was usually as fast as that check plus Light
and a whole-request fallback.

For a new request or a prefix that has changed, see the
[comparison of 96 complete requests](#what-does-one-long-request-cost-in-rust).
The [test with a separate timer per request](#what-if-the-caller-only-has-one-request)
covers calls separated by other memory-intensive work. These measurements
use the retained Rust scorer. The [experimental read orders](first-pass.md#can-we-get-the-same-counts-with-cheaper-reads)
are separate.

## What stayed the same?

The [raw input](../lab/agent/README.md#frozen-input) came from
[SWE-Gym OpenHands trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories).
We serialized tools and messages into compact JSON lines and stopped
immediately before each new assistant turn. The first request in each
episode had at least 64 KiB of history. We then replayed eight additions,
usually the assistant's action followed by a tool result.

These are counts of exactly that UTF-8 serialization. Provider chat
templates, omitted system instructions, multimodal charges and hidden
reasoning can change the count a service reports. A bill or a cache hit
is insufficient to reconstruct the raw prefix count. Use the same bytes,
tokenizer and raw counting rules when starting a checkpoint. Start
over after editing the history, changing models or compacting messages.

The [first panel](../lab/agent/issues.json) contained **1,024 additions**.
The median starting history was 94,937 bytes, the median addition
2,003 bytes and the largest addition 31,992 bytes. The 3.43 MB of
new text produced 137.62 MB of requests if presented in full each time.
This 40× difference measures input volume. A bounded sampler can touch
less data, and full Tocolo can maintain its own exact stream.

For GPT-5.5 the median initial request held 28,069 tokens and the
median addition was 554 tokens. The largest final request had
140,432 tokens. We kept the same requests across all comparisons.

## What does error mean here?

Each full request is labeled independently, including the initial one.
For each update, subtract successive reference counts to find the actual
change. Do the same for the estimator. Sum absolute errors and divide by
the total number of true new tokens. This is weighted absolute percentage
error (WAPE). For total error use the entire resulting requests in both
the numerator and denominator. A large known prefix can dilute total error.

The [control checks](../lab/agent/results/controls.csv) cover 5,760
request boundaries, including the initial requests. Full Tocolo and its
stream matched every independent count. Hugging Face Tokenizers 1.0.0
matched every independent sequence of token IDs by digest. The references
were tiktoken 0.14.0 or Python tokenizers 0.22.2, with padding, special
wrappers and truncation disabled. We used the original tokenizer JSON
where available and [converted ordinary merge ranks](../lab/agent/truth.py)
for GPT-5.5 and Qwen 4.

We tested five profiles. Qwen 3.5 and Qwen 4 had identical reference ID
sequences throughout this panel. To give each distinct reference equal
representation, the pooled numbers combine the GPT-5.5, Gemma 4, Llama
4 and Qwen 4 rows and omit Qwen 3.5. We sum token errors before dividing.
The [individual rows](../lab/agent/results/accuracy.csv) retain both Qwen
estimates. Their Light weights and their implementations can differ.

| Counting method | Starting count | Error on new tokens | Error on running total |
|---|---|---:|---:|
| Full Tocolo stream | Exact | 0% | 0% |
| Tokenizers 1.0, encode each entire request | Recount | 0% | 0% |
| Default sampled Tocolo, subtract totals | Recount | 41.13% | 0.73% |
| Pair128, subtract totals | Recount | 65.16% | 2.69% |
| Bytes ÷ 4 | Recount | 19.85% | 20.12% |
| Unicode scalars ÷ 4 | Recount | 19.92% | 20.14% |
| Light v3 stream | Full estimated scan | 3.18% | 2.49% |
| Pair128 stream | Full estimated scan | 2.89% | 2.31% |
| Pair128 stream | Sampled estimate | 2.89% | 2.72% |
| Add bytes ÷ 4 per message | Known once | 19.82% | 2.18% |
| Add standalone Pair128 per message | Known once | 3.43% | 0.32% |
| **Rolling Pair128** | **Known once** | **2.89%** | **0.26%** |
| Average both alignments | Known once | 2.77% | 0.26% |

Each new full-text sample depends on the length. Appending a short log
entry can move the sample from prose to identifiers in the same old
history. An estimate may even decrease while the request grows. In
contrast, the rolling update keeps the previous contributions fixed,
apart from the few that can see the new bytes.

## Why three bytes are enough

[Pair128](first-pass.md) predicts the number of token starts at a pair
of adjacent bytes. Its two lookups use four bytes in all, from one byte
before the pair through one byte after it. In the single-alignment loop,
at most the last pair can cross the former end. Keeping the last three
bytes and the parity of the length lets the [Rust prototype](../lab/agent/state.rs)
subtract that pair's previous score, replace the missing context and
add the new pairs. Store fractional contributions and round only the
reported total. A copy of the state can start another branch.

This is an identity for the estimator's unthinned pair score. Exact BPE
boundaries can move much further. The rolling experiment does not use
the one-shot estimator's short-string policy or uniform-run overrides.
It reads every appended byte. For a known initial count, constructing
the plain state reads only the prefix length and up to three final bytes.
An exact count of that prefix has its own cost if it is unavailable.

[Splitting each update](../lab/agent/results/fragments.csv) into eight
or 64 smaller writes changed **zero** rolling end-of-turn counts.
For 64 pieces the median write was 31 bytes. Independently estimating
each piece and adding the rounded answers changed all 4,096 resulting
totals across the four pooled profiles and raised update error from
3.43% to 5.40%. Both exact standalone tokenizers happened to add up on
the original whole JSON messages. Do not rely on this for arbitrary cuts.

## Would it catch an overflow?

For each hypothetical budget, evaluate only steps whose previous
request still fit. Count a crossing once. The test asks whether an
application can accept an estimate far below the limit and recount
the rest exactly. The same issue can contribute to several budgets
and models. These decisions are correlated.

| Raw token budget | Decisions | True crossings | Missed by rolling alone | Exact rechecks with 1% held back | Still missed |
|---|---:|---:|---:|---:|---:|
| 32,768 | 1,899 | 105 | 3 | 147 | 0 |
| 65,536 | 3,577 | 22 | 1 | 34 | 0 |
| 131,072 | 4,082 | 5 | 1 | 6 | 0 |

All initial prefixes had already passed 16,384 tokens. With a 1% reserve
and a known seed, 187 of 9,558 decisions would have needed an exact check.
The absence of misses in this test provides no guarantee. Using an
estimated seed with the same reserve missed 40 crossings. Even with
5% held back, 15 remained. For a hard limit use the exact tokenizer and
the correct input format. See [all budgets](../lab/agent/results/budgets.csv).

## Would the result repeat on other issues?

We [fixed the methods and decision rules](../lab/agent/CONFIRM.md) before
scoring [128 different issues](../lab/agent/confirm.json) from the next
shard. The median starting history grew to 109,998 bytes. The median
addition was 1,818 bytes. The largest was 33,242 bytes. Final requests
ranged from 77,678 to 388,218 bytes. These cases test fresh issues from
the same coding workload. Other types of agents may behave differently.

[Full Tocolo, its stream and Tokenizers 1.0](../lab/agent/results/confirmation/controls.csv)
again agreed with the independent labels at all 5,760 boundaries. Both
Qwen profiles again had the same ID sequences. The tables below use
the same four distinct references as before.

### Estimating a large request in one pass

| Method | Final request WAPE | Worst profile WAPE | Under by more than 10% out of 512 |
|---|---:|---:|---:|
| Full Tocolo or Tokenizers 1.0 | 0% | 0% | 0 |
| Sampled Tocolo | 0.90% | 1.03% | 0 |
| Pair128, all pairs | 1.95% | 3.11% | 0 |
| Pair128, existing sample | 2.09% | 3.21% | 0 |
| Pair128, half sample | 2.69% | 3.54% | 2 |
| Fixed 8 KiB sample | 2.56% | 3.32% | 1 |
| Fixed 4 KiB sample | 2.87% | 3.32% | 1 |
| Fixed 2 KiB sample | 3.92% | 4.63% | 6 |
| Bytes ÷ 4 | 19.12% | 28.48% | 453 |

For the [fixed samples](../lab/agent/bounded.rs), take one window per
interval and stagger its position using successive multiples of the
inverse golden ratio. This helps keep the windows from repeatedly
landing at the same position in a periodic record. The [development
stress test](../lab/agent/results/patterns.csv) compares the samples
with the unthinned estimator, while the table uses actual token counts.
The size describes scored interior bytes. Window context and edges
require extra reads. These requests all begin with a JSON object.

Even the best sampled counts can be off by thousands of tokens. On the
second panel the default Pair128 sampler underestimated one final request
by 5,494 tokens. The 4 KiB variant missed one actual overflow even
with 5% of the budget reserved. Neither accuracy here nor a margin is
a safe substitute for exact counting.

### Estimating what changed

| Update method | New token WAPE | Total WAPE | Updates under by more than 10% out of 4,096 |
|---|---:|---:|---:|
| Subtract Pair128 estimates | 83.46% | 2.33% | 1,856 |
| Subtract bytes ÷ 4 | 19.59% | 19.35% | 2,510 |
| Light v3 stream, from empty | 3.07% | 2.55% | 13 |
| Rolling, estimated seed | 3.02% | 2.32% | 8 |
| Rolling, known seed | 3.02% | 0.225% | 8 |
| Both alignments, known seed | 2.82% | 0.218% | 3 |
| Corrected, known seed | 2.77% | 0.185% | 3 |
| Corrected, 4 KiB per addition | 3.03% | 0.200% | 4 |
| Corrected, 2 KiB per addition | 3.48% | 0.230% | 12 |
| Corrected, 1 KiB per addition | 4.38% | 0.273% | 57 |

[Full results](../lab/agent/results/confirmation/accuracy.csv) include
each profile, maximum errors, net growth and final totals. The unadjusted
stream's worst profile was Gemma 4 at 3.78% WAPE on additions. Even
so, the largest single shortfall reached 1,234 tokens. The 1 KiB
variant exceeded the 1% limit on large undercounts.

**Correction** uses one comparison between a known prefix count A and
a sampled estimate E of the same prefix. Multiply the cumulative change
by `(1 + min(A / E, 2)) / 2`, round and add A. This carries forward
half the observed relative error, capped to limit the influence of a bad
estimate. The adjustment costs an extra estimate at initialization.
No new exact count is used during the eight updates. This helped on
coding agents, with net-growth error of 1.98% versus 2.40% for the
plain state. It assumes that the new material resembles the prefix.
A tool may return a very different mixture of data.

**Splitting matters.** On both panels full Tocolo's stream returned
the correct end-of-turn count at one, eight and 64 writes per turn.
Adding standalone exact counts for 64 writes produced 5.05% update
error on the first panel and 6.79% on the second, for both full Tocolo
and Tokenizers 1.0. Each of the 4,096 pooled second-panel totals changed.
The [second fragmentation test](../lab/agent/results/confirmation/fragments.csv)
found no changes for plain or corrected rolling. The fixed 2 KiB
update policy changed 2,900 totals. Use fixed sampling only on complete
messages with consistent boundaries.

**The earlier 1% reserve failed to transfer.** In [9,506 more decisions](../lab/agent/results/confirmation/budgets.csv)
there were 100 true crossings. Plain rolling with a known seed missed
six with no reserve and two with 1% reserved, performing 157 exact checks
in the latter case. With a 2% reserve it missed zero and needed 208 checks.
Corrected rolling missed eight with no reserve and zero with 1%, with
159 checks. An estimated seed still missed 28 with a 1% reserve and two
with 5%. The errors of a whole request and the errors on new tokens
answer different questions.

### Did correction and smaller samples earn their cost?

On the [first 32 issues](../lab/agent/results/confirmation/times.csv)
the original rolling loop took 521–526 ns and the corrected version
569–629 ns per turn. For those same 256 additions, WAPE pooled over
four distinct references fell from 2.74% to 2.38%. Both estimates
passed the speed and accuracy targets on all five profiles.
The reference stream took 14.0–15.5 µs. The median per-profile change
for correction was **9.2% more time and 11.3% less estimated energy**.
Both require the prefix count. Comparing it to an estimate also
increased setup from 17–21 ns to 5.8–6.6 µs per history, excluding
the cost of obtaining that count.

The reduction in error on all 128 issues justifies considering correction
on this workload. The speed penalty narrowly met the 10% allowance
in the main run but rose to 14.3% in the subset with background load
at or below 10%. Later [tests with previous counts](#can-previous-counts-correct-a-later-estimate)
also show why a single adjustment cannot be assumed to travel well.

The 2 KiB cap per complete addition saved only 4.7% of the ordinary
rolling time, below the 20% target. The 1 KiB cap saved 32.8% but had
too many large misses. For a **new final request**, the primary 4 KiB
sample took 3.81–4.10 µs versus 6.64–7.80 µs for variable sampling.
It saved 46% of median time and 65% of estimated energy. WAPE on the
timed requests rose from 1.97% to 2.63%. Both still met the targets
on all five timed profiles. Even so,
the [wider test with new scores](#can-we-cap-the-work-at-two-or-four-kib)
found input types for which this cap was too small.

[Full second-panel results](../lab/agent/results/confirmation/accuracy.csv) ·
[CPU checks](../lab/agent/results/confirmation/guard.csv)

## Trying it in Rust

Use the opt-in `experimental` feature and one checked [Pair128
pack](../lab/cache/README.md#a-single-small-scorer-per-profile).
A [checkpoint](../src/v3/pair128_stream.rs) was 64 bytes on the test Mac,
including the borrowed table reference. It allocates nothing and starts
no threads. Its size is an implementation detail. It holds the running
score, lengths, profile and last three bytes. The history can be discarded.

```rust
use tocolo_light::v3::experimental::Pair128;

fn compare_tools(
    counter: Pair128<'_>,
    history: &str,
    known_count: Option<u64>,
    first_result: &str,
    second_result: &str,
) -> Option<(u64, u64)> {
    let initial = known_count.unwrap_or_else(|| counter.tokens(history));
    let checkpoint = counter.resume(history, initial)?;
    let mut first = checkpoint;
    let mut second = checkpoint;
    Some((first.push(first_result)?, second.push(second_result)?))
}
```

Both values are **estimated totals** for alternate continuations of the
same history. To consume sequential writes, keep pushing onto the same
state. Without a prior request, start with `counter.stream()`. To seed
from an estimate quickly, call `counter.tokens(history)` once, then
`resume` as shown. An inconsistent empty input or count greater than
the byte length is rejected. The library cannot check that the count
actually belongs to these bytes. A push that would overflow the length
returns `None` and leaves the state unchanged.

For a resumed estimate, `total_bytes` includes the supplied history.
`sampled_bytes` counts the new bytes processed by this state. The
`Full` mode describes coverage of those new bytes. The supplied count
itself may have been sampled. The score does not guarantee monotonic
growth at every write. Only use matching UTF-8 text and this pack's
tokenizer, with every separator included.

The [linked Rust check](../lab/agent/results/integrated/parity.csv)
replayed 256 sessions across five profiles. The current Rust crate matched
the private prototype at all 103,680 comparisons for three initializations
and three write sizes, including the initial state and every end of turn.
The 34,560 additional control comparisons for the prior one-shot counter,
v3 stream and full Tocolo stream also matched. No wrapper or network
request is needed. The correction and fixed sample caps remain lab
experiments.

### What if each turn arrives in many pieces?

**Ask for one count per turn if you can.** Asking for 64 live updates
cost about three times as much in Light. Each piece still took only
26–30 ns. Every split produced the same Light estimate at the end of
the turn. Independent exact counts of the pieces can disagree with
the count of the whole text because tokens can span the joins.

The [linked comparison](../lab/agent/LINKED.md) used the original
Pair128 weights and the first 32 sessions from the second panel.
We measured 256 turns with a median length of 1,879 bytes. The
fragmented version scored 16,384 pieces with a median length of
29 bytes. Both streams return an answer after every write.

| Initialized stream | Time per write | Estimated energy per write | Time for one turn |
|---|---:|---:|---:|
| Exact, whole turn | 14.45–16.21 µs | 45.9–79.7 µJ | 14.45–16.21 µs |
| Light, whole turn | 556–570 ns | 1.66–1.71 µJ | 0.56–0.57 µs |
| Exact, 64 writes | 473–566 ns | 1.76–2.77 µJ | 30.24–36.20 µs |
| Light, 64 writes | 26–30 ns | 77–92 nJ | 1.69–1.92 µs |

These are the ranges of five profile medians over 11 rotations.
Light's advantage over the exact stream was 25.9–28.4× for whole
turns and 15.8–21.4× for fragmented turns. Restricting to the
[quieter rotations](../lab/agent/results/integrated/times.csv)
gave 25.9–31.5× and 15.9–21.4×. We checked every timed output
against the saved results. Accuracy labels apply at turn boundaries.
On these [same inputs](../lab/agent/results/matched.csv), Light had
2.74% pooled growth WAPE at both write sizes. Adding independent
Tocolo or Tokenizers counts gave 0% error for whole turns and 6.20%
for 64 writes. Bytes divided by four gave 18.05% and 16.68%.

The linked version was 1–11% faster than the private prototype on
whole turns. For fragmented turns it won three comparisons and lost
two by up to 7.1%. Its median relative energy was within 1% of the
prototype in both tests. There is little evidence of a systematic
cost to calling the library from Rust.

For **eight fragmented turns including the initial history**, exact
streaming took 434–508 µs across profiles. Light took 201–226 µs
if it had to obtain an exact starting count, 35–36 µs scanning the
prefix with Light or 21–24 µs sampling the prefix once. This excludes
loading the counters, obtaining the bytes and splitting the text.
The [later test with new weights](#how-fast-are-the-new-scores-on-held-out-issues)
uses whole turns.

[Write sizes](../lab/agent/results/integrated/inputs.csv) ·
[Timing and energy](../lab/agent/results/integrated/times.csv) ·
[CPU checks](../lab/agent/results/integrated/guard.csv)

### Try a growing request locally

After [generating the packs](../lab/agent/README.md#expanding-the-fixed-recipe-to-all-19-reference-profiles),
compare the SHA-256 of the file with the corresponding
[tables entry](../lab/agent/family_fit.json) for `all4-1`. Profile 0 here
means GPT-5.5. Run the [append example](../examples/append.rs)
from the root of the worktree.

```sh
pack=target/climb/cache/agentlab/families/all4-1-0.tlp
shasum -a 256 "$pack"
cargo build --release --locked --offline --features experimental --example append
printf '%s\n' '{"role":"user","content":"Show the diff."}' '{"role":"tool","content":"No changes."}' | target/release/examples/append "$pack"
```

Each row gives cumulative byte length, estimated tokens and the
signed change from the preceding row. The first row describes the
starting state. Standard input is literal UTF-8, including line endings.
The example can also accept a prefix file after the pack. It estimates
that file once and continues from there. Supply its known raw count as
the third argument to skip the initial estimate. The example reads the
file into memory. In an application `resume` can borrow an existing
string and needs only its length and last three bytes.

## Can a stream do fewer lookups?

The [sparse experiment](../lab/agent/RESIDUAL.md) keeps the two-byte
base score for every pair. The primary candidate reads one 64-bit word
for four base scores. The word contains enough context for three of the
four signed adjustments. Skip the fourth and increase the other adjustment
weights by one third when preparing the table. The period is tied to the
absolute pair position so splitting a turn cannot change the result.

This was the only simple reduction tested that kept WAPE under 5% in
all 152 profile and workload comparisons on **previously seen** long
inputs. The 152 comparisons combine eight groups of texts with 19
profiles. These full scans do not sample. Their mean WAPE rose from
2.73% to 2.86%. Underestimates by more than 10% rose from 188 to 292
out of 63,726. Some cheaper alternatives looked attractive on coding
agents but failed on ordinary text.

We [froze these alternatives](../lab/agent/residual_packs.json) and
then scored [128 different issues](../lab/agent/reserve.json) with the
same rules. The median added message was 1,688 bytes. All [exact controls](../lab/agent/results/residual/controls.csv)
again matched. The [fragment test](../lab/agent/results/residual/fragments.csv)
verified every turn boundary across the seven rolling scorers and all
profiles after splitting each addition into 64 pieces.

| Third set of issues | New token WAPE | Worst profile WAPE | Under by more than 10% out of 4,096 |
|---|---:|---:|---:|
| Original rolling | 3.12% | 4.85% | 3 |
| Three of four adjustments | 3.19% | 4.90% | 4 |
| Double every other adjustment | 3.29% | 4.95% | 5 |
| Double every other with conditional means | 3.28% | 4.94% | 3 |
| Triple one in four | 3.66% | 4.74% | 5 |
| Quadruple one in four | 3.64% | 5.18% | 21 |
| Triple one in four with a fitted base | 3.67% | 5.31% | 16 |
| Light v3 stream | 3.69% | 5.91% | 3 |
| Subtract sampled Pair128 totals | 82.38% | 90.38% | 1,904 |
| Subtract bytes ÷ 4 | 21.50% | 29.98% | 2,489 |

The [full table](../lab/agent/results/residual/accuracy.csv) shows why
aggregate error alone is insufficient. A single 45,773-byte terminal
log added **32,709 Gemma 4 tokens**. Plain rolling reported **26,978**,
a shortfall of **5,731**. Three of four missed by 5,669. The log contained
over 2,000 escaped cursor control sequences and over 2,000 escaped line
breaks. It was also a difficult case for Qwen. In this panel, a 1% reserve
with a known seed caught all 112 [budget crossings](../lab/agent/results/residual/budgets.csv).
That says little about risk at other limits, especially one near such a log.

### What did fewer lookups actually save?

On [the timed subset](../lab/agent/results/residual/times.csv),
using three adjustments in four took 458–511 ns and 1.22–1.30 µJ
per update. The original took 512–523 ns and 1.55–1.56 µJ. All five
profiles got faster, saving a median 10.5% of time and 16.5% of
estimated energy. Restricting to rotations at or below 10% background
load shrank the median time saving to 6.1%. The latter comparison
has just three qualifying rotations for one profile.

**The result depends on the issues.** On those first 32 histories
the terminal log above lifted Gemma 4 growth WAPE to 5.81% on the
original and 5.90% on three of four. Both cleared 5% on the full
128-issue accuracy panel. Both cleared the combined speed and accuracy
test on only four of the five [matched rows](../lab/agent/results/matched.csv).
The 27% median time saving from tripling one adjustment in four
also came with a Gemma 4 failure on this timed subset.

### Do sparse lookups work with the newer scores?

We [replayed](../lab/agent/SPARSE.md) the same lookup patterns on
the later `all4-1` coefficients. This was an accuracy test on previously
labelled data. The eight workloads combine four panels and two formats,
with 19 profiles. The Rust counts agreed with independent integer sums
for every method and every addition.

| Adjustments per four pairs | Comparisons at or below 5% WAPE | Pooled WAPE | More than 10% low | More than 10% high |
|---|---:|---:|---:|---:|
| All four | 151 / 152 | 2.78% | 57 | 2,153 |
| Three, scaled by 4/3 | 150 / 152 | 2.83% | 88 | 2,289 |
| Two, doubled | 151 / 152 | 2.91% | 173 | 2,550 |
| One, tripled | 152 / 152 | 2.65% | 162 | 4,916 |
| One, quadrupled | 148 / 152 | 3.17% | 1,182 | 4,319 |

Counts in the last two columns are out of 130,872 correlated
updates. Keeping only three adjustments caused a new failure on
literal search results and added 0.13–0.26 percentage points of
WAPE on coding, above the 0.10 allowance. Tripling one in four
looks attractive when pooling the workloads because long search
responses dominate the token total. On compact coding messages
it raised WAPE from 1.28% to 2.52%. Severe misses of at least
512 tokens and over 10% rose from one to three across the full set.

**Retain the original rolling loop.** None of the reductions met
the transfer criteria. Improving the order in which we fetch inputs
for a fresh request is a separate opportunity that can preserve
every score.

[Transfer summary](../lab/agent/results/sparse/summary.csv) ·
[Each profile](../lab/agent/results/sparse/accuracy.csv) ·
[Timing CPU checks](../lab/agent/results/residual/guard.csv)

## Can we recognize a bad tool log before trusting the estimate?

Repetition was an obvious suspect after the 5,731-token miss. On the
first three panels a [small detector](../lab/agent/WARNING.md) flagged
10 of 3,072 complete messages. It caught 29 of the 49 undercounts of
at least 512 tokens, including all nine that also exceeded 10% of
the true addition. The nine cases include several tokenizers on the
same input. The detector samples 512 four-byte windows in a message
of at least 16 KiB and estimates diversity with a 256-bit set.

**The detector failed on fresh issues.** The [fourth panel](../lab/agent/warning.json)
had 1,024 turns with 128 different issues. All [exact controls](../lab/agent/results/repetition/controls.csv)
again matched. The detector flagged zero turns and caught none of
the 12 large undercounts. All 12 occurred on Gemma 4. None exceeded
both thresholds, so recall for that more severe category is unknown.
We also cannot infer the cost of triggering a fallback from a run
where the trigger never fired.

Counting every addition of at least 16 KiB exactly caught all 12.
That required a full counter for 36 messages on 18 issues. Those
messages accounted for 3.52% of turns and **27.79% of added bytes**.
The simple length rule exceeded the 1% target for how often to fall back.
It added separately counted pieces, which can miss merges at the join.

| Fourth panel, four distinct references | WAPE on additions | WAPE on resulting requests | Largest undercount on an addition |
|---|---:|---:|---:|
| Rolling, known prefix | 2.83% | 0.211% | 642 |
| Rolling with the repetition check | 2.83% | 0.211% | 642 |
| Exact addition at 16 KiB or more | 2.07% | 0.149% | 389 |
| Rolling, sampled prefix | 2.83% | 2.47% | 642 |
| Earlier Light v3 stream | 3.47% | 2.56% | 422 |
| Subtract Pair128 totals | 81.62% | 2.38% | 4,862 |
| Subtract bytes ÷ 4 totals | 19.04% | 18.77% | 6,963 |

[Rare errors](../lab/agent/results/repetition/warnings.csv) ·
[Full comparison](../lab/agent/results/repetition/accuracy.csv) ·
[Overflow decisions](../lab/agent/results/repetition/budgets.csv)

Even the length rule missed the same eight of 124 budget crossings
as plain rolling with a known prefix and no reserve. In this replay
a 1% reserve caught all of them. Starting from a sampled prefix missed
30 with that reserve. These decisions depend on the chosen budgets.

### What did the fallback cost?

On [all 1,024 turns](../lab/agent/results/repetition/times.csv) plain
rolling took 438–456 ns with estimated process energy of 1.83–2.06 µJ.
The warning alone took 452–492 ns including the rolling update. It
added 11.6% to median relative time across the five profiles, above
the 10% allowance, with almost unchanged median energy. Since it never
fired, its exact fallback costs cannot be inferred from this test.

Using a separate exact count for every addition of 16 KiB or more
took 3.68–4.55 µs and 12.8–21.5 µJ per turn averaged over the panel.
That was only 2.69–3.19× faster than an exact stream. Loading the full
counter with that policy also brought initial setup to 9.1–50.6 ms
versus 51–62 µs for plain rolling. These setup costs are separate
from the per-turn measurements. **Keep both rules out of the library.**

[Repetition test plan](../lab/agent/WARNING.md) ·
[CPU checks](../lab/agent/results/repetition/guard.csv)

## How much evidence do the first four panels give us?

Taken together, these panels contain 512 different coding issues,
4,096 additions and 23,040 profile and request boundaries including
initial histories. Every independent label matched full Tocolo, its
exact stream and the Tokenizers 1.0 sequence digest. The four distinct
references give 16,384 measurements of growth. They share the same
4,096 messages.

| Method | WAPE on additions | 95% interval | Additions under by more than 10% | Largest shortfall |
|---|---:|---:|---:|---:|
| Full Tocolo stream | 0% | 0–0% | 0 | 0 |
| Original rolling Pair128 | 2.96% | 2.79–3.16% | 30 | 5,731 |
| Earlier Light v3 stream | 3.34% | 3.14–3.57% | 28 | 616 |
| Bytes ÷ 4 per new message | 19.98% | 18.89–21.23% | 10,365 | 21,265 |
| Subtract Pair128 samples | 77.43% | 72.44–82.68% | 7,496 | 5,939 |

Across 10,000 [paired bootstrap draws](../lab/agent/intervals.py),
resample issues within each panel. Keep all turns, tokenizers and
methods for an issue together. The 2.5th and 97.5th percentiles give
the interval. This measures variability across these issues. It cannot
capture the difference between coding agents and other applications
or between machines. These are descriptive intervals. They do not
adjust for selection of methods or multiple comparisons.

On the same issues, rolling improved on the earlier stream by 0.38
percentage points with a paired interval of 0.13 to 0.63 points.
It also had larger rare misses. The nine severe shortfalls came from
just four issues. Of the 16,384 updates, the estimate from moving the
one-shot sample stayed flat or fell 3,812 times. All actual counts grew.

On the second panel, the prefix adjustment reduced update WAPE by
0.25 points with an interval of 0.10 to 0.41. On the third panel,
dropping one in four corrections increased error by 0.075 points
with an interval of 0.041 to 0.113. See the [complete results](../lab/agent/results/intervals.csv)
for per-profile results, total counts, net changes and error tails.

## Can one set of scores handle coding agents better?

The [optimizer](../lab/agent/adapt_fit.rs) changes the values in the
two tables. There are still 128 KiB of scores per profile. The Rust
loop still reads the same bytes, makes the same two lookups and adds
their signed contributions for each pair. All learning happens during
development. The counter has no new model to run or decision to make.

We used 14,173 unique tool additions from 1,166 separate issues. We
tested changes to the pair scores alone, to the corrections alone and
to both together, then added a mixture of older training data. The
[plan](../lab/agent/ADAPT.md) explains why we selected a fit with
fewer large undercounts on other text. Here `fit` means that set
of scores. The public Light settings are unchanged.

Two more tests held out 128 issues each from the last shard, after
excluding all earlier issues and training examples. Each history
already had at least 64 KiB. Median updates were 1,870 and 1,675
bytes respectively. The first test reached a median **184 kB**
per request. All 26,880 additional profile and request boundaries
matched the independent count, regular and streaming Tocolo and
the Tokenizers ID digest. Both tests reuse the same kind of agent
and JSON representation as training. Code or log format can matter.

### How many tokens did each addition consume?

| Method | 32 updates, 16,384 comparisons | 8 updates, 4,096 comparisons | Under by >10% across both | Largest shortfall |
|---|---:|---:|---:|---:|
| Full Tocolo stream | 0% | 0% | 0 | 0 |
| **Fitted rolling Pair128** | **1.23%** | **1.39%** | **3** | **1,190** |
| Fitted with 2 KiB cap per update | 2.48% | 2.33% | 23 | 2,115 |
| Original rolling Pair128 | 2.81% | 3.27% | 24 | 3,731 |
| Earlier Light v3 stream | 4.12% | 3.92% | 21 | 564 |
| Bytes ÷ 4 per update | 20.05% | 22.32% | 11,727 | 22,918 |

The fitted stream reduced growth WAPE by 56% and 58%. Paired 95%
intervals for the reduction were 1.50–1.67 and 1.57–2.27 percentage
points. It passed both prospective accuracy checks. Its signed biases
were +0.20% and +0.12%. Growth WAPE for the worst profile was 1.39%
and 1.52% respectively. Across both tests the 95th percentile of
individual errors was about 4.5% in each set. Splitting each update
into 64 writes preserved every measured boundary for all three
initializations of the fitted stream. The cap assumes a complete
message. It cannot promise the same result after arbitrary splitting.

The second test includes **two undercounts of at least 512 tokens**
with the fitted stream. Both were within 10% of the actual changes.
The earlier Light v3 stream had a smaller worst miss. A second fit
using midpoint targets reduced WAPE further to 1.13% and 1.25% but
had more large percentage shortfalls on the other development tasks.
These results do not justify treating an estimate as an upper bound.

### How accurate was the final total?

| Information available | Method | 32 updates | 8 updates |
|---|---|---:|---:|
| Just the final string | Full Tocolo sampled | 1.47% | 0.87% |
| Just the final string | Original Pair128 | 2.14% | 2.20% |
| Just the final string | Fitted Pair128 | 1.25% | 1.30% |
| Just the final string | Fitted with 2 KiB cap | 3.00% | 3.06% |
| All pieces from the start | Fitted scan | 0.42% | 0.46% |
| Sampled the starting history once | Fitted rolling | 0.80% | 1.28% |
| Already knew the starting count | Fitted rolling | 0.29% | 0.13% |

With a known count the error on the first set grew from 0.19% after
eight updates to 0.24%, 0.27% and 0.29% after 16, 24 and 32. This
small total error includes an initially exact history. Subtracting
the fitted sample totals of successive requests gave **75.6% and
82.7%** growth error. Keep a state for additions.

In the 32-update [budget replay](../lab/agent/results/adapt32/budgets.csv),
a fitted stream with known seed missed 15 of 533 actual crossings.
Reserving 1% for error caught all 533 with 774 exact checks in 35,417
decisions. Starting with a sampled prefix still missed 36 crossings
at that margin. On the [replication](../lab/agent/results/adapt8/budgets.csv)
the respective figures were zero and 13 of 127. A margin can reduce
risk. Only an exact check of the final payload can enforce a hard limit
for these tokenizers.

[32-update results](../lab/agent/results/adapt32/intervals.csv) ·
[8-update results](../lab/agent/results/adapt8/intervals.csv) ·
[Error by turn](../lab/agent/results/adapt32/drift.csv)

### Does tool calibration carry over?

No across-the-board improvement. On [43,109 older evaluation texts](../lab/agent/results/domains/summary.csv)
longer than 512 bytes, the fitted one-shot sampler increased error on
all three collections. Full Tocolo agreed with the archived counts on
all 215,545 profile and text pairs.

| Collection | Original | Fitted | Earlier Light v3 | Bytes ÷ 4 |
|---|---:|---:|---:|---:|
| FLORES, 5,352 joined passages | 4.02% | 4.53% | 2.62% | 31.45% |
| WiLI, 36,925 paragraphs | 3.03% | 3.56% | 1.87% | 29.22% |
| LongBench, 832 contexts | 3.84% | 4.15% | 1.99% | 15.20% |

Gemma 4 reached 5.19% on FLORES. On WiLI the number of undercounts
above 10% went from 3,778 to 6,508 over four distinct references.
This rules out the tool fit as a general replacement.

## Can the same two tables handle different message formats?

We had a reason to try one more change. The training data already
contained over 180,000 short multilingual texts. We grouped those
examples by source and language into longer paragraphs, counted
their exact concatenations, then included those in the offline fit.
The [selected table](../lab/agent/LANGUAGE.md) has the same 128 KiB
layout, two lookups and arithmetic. Here **mixed** refers to
`exact-all-4`, and **tool** to the previous `floor-all-4` fit.
The name `exact` in a training file describes the reference targets.
Every Pair128 answer is an estimate.

In development, this recovered most of the lost ground on other texts.
One-shot error went from 4.53% to 3.80% on FLORES, 3.56% to 2.88% on WiLI
and 4.15% to 3.83% on LongBench. Then we froze the table and rechecked
it on a seventh group of 128 issues. These came from pandas (98), Dask
(17) and Pydantic (13). There was no exact match with any training
addition. The workloads still share tools and code with training.

The same 2,048 additions were evaluated twice. In one replay the
message bodies were escaped JSON strings. The second put them on
separate lines with literal quotes and newlines. This is **one group
of issues**, with 8,192 growth comparisons per format across four
references. All 21,760 boundaries including starting requests and
the fifth profile matched exact Tocolo, its stream and the Tokenizers
ID digest. Repeating each addition as 64 writes produced identical
final counts in every mixed stream.

| Task | Compact JSON | Literal bodies |
|---|---:|---:|
| Growth, bytes ÷ 4 per update | 20.85% | 18.71% |
| Growth, original rolling | 2.92% | 3.20% |
| Growth, tool rolling | 1.34% | 2.47% |
| **Growth, mixed rolling** | **1.37%** | **2.38%** |
| Growth, mixed with 2 KiB cap | 2.52% | 2.96% |
| Growth, mixed with 4 KiB cap | 1.91% | 2.54% |
| Growth, subtract mixed samples | 82.29% | 85.08% |
| Final, full Tocolo sampled | 1.21% | 0.94% |
| Final, original Pair128 | 2.17% | 2.89% |
| Final, tool Pair128 | 1.33% | 1.88% |
| **Final, mixed Pair128** | **1.33%** | **1.76%** |
| Final, mixed estimated prefix then rolling | 1.03% | 1.61% |
| Final, mixed full scan | 0.50% | 1.43% |
| Final, mixed known prefix then rolling | 0.22% | 0.55% |

Against the original rolling table, growth error fell by **53%**
and **26%**. Paired 95% intervals for the decreases were 1.45–1.64
and 0.71–0.94 percentage points. This passes the 25% target, narrowly
on literal text. In the same order, 6 and 8 additions fell short by
more than 10%. The largest misses were 499 and 587 tokens. Signed
bias rose from +0.07% on JSON to +1.78% on literal text. This matters
when deciding how much context to discard. A systematic overestimate
can throw away useful text.

The known-prefix replay missed 11 of 278 budget crossings on JSON
and zero of 247 on literal text. With a 1% reserve it missed none in
either test, with 397 of 19,058 and 380 of 19,997 exact verifications.
With a sampled initial prefix it missed 25 and two respectively at the
same reserve. A 5% reserve still missed one crossing on JSON.

[JSON results](../lab/agent/results/languages/records/intervals.csv) ·
[Literal results](../lab/agent/results/languages/plain/intervals.csv) ·
[Budget test](../lab/agent/results/languages/records/budgets.csv)

### What about other uses?

After picking the table, we measured 6,010 more historical evaluation
texts over 512 bytes. These were outside the development comparison.
All 30,050 independently calculated counts agreed with full Tocolo.

| Collection | Texts | Original | Tool | Mixed | Worst mixed profile | Earlier Light v3 | Bytes ÷ 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TyDi QA | 2,594 | 3.67% | 3.83% | 3.81% | 4.17% | 2.44% | 28.95% |
| English dialogue | 340 | 1.95% | 1.88% | 2.05% | 2.54% | 1.32% | 7.98% |
| Rust source | 376 | 3.35% | 3.52% | 3.46% | 4.12% | 2.46% | 31.52% |
| XQuAD | 2,700 | 4.63% | 4.66% | 4.79% | **5.34%** | 2.68% | 36.83% |

The mixed table had higher error than the original on each collection.
Each increase was within 0.25 percentage points. The broader accuracy
test still **failed**. Llama 4 on XQuAD exceeded the 5% target and
the pooled error on Spanish passages was 6.73%, with +6.21% bias.
The earlier Light v3 model was consistently more accurate here.

One important detail about pooling is specific to these texts. Qwen 3.5
and 4 produced the same IDs throughout the coding replays. Their
counts [differ elsewhere](../lab/agent/results/languages/reference_differences.csv),
including on 161 TyDi passages and 234 XQuAD passages. We retained the
planned GPT, Gemma, Llama and Qwen 4 pool for comparisons and show a
[second average using all five](../lab/agent/results/languages/transfer.csv).
Including Qwen 3.5 changes the mixed estimate on each of these four
collections by at most 0.13 percentage points. It leaves the conclusion
unchanged. All five profiles use their own labels and fitted tables.

## One table for both formats

The important change was in the examples used for training. We
rendered the same 14,173 training additions as both JSON and literal
text and added 25,173 longer documents. Most were full paragraphs
from the same WiLI training split. Using whole paragraphs let the
fit see what a heading or a list looks like in context. We also
tested several ways to weight a token of error across different
lengths and languages. [The selection log](../lab/agent/PROSPECT.md)
compares 54 fits. The selected `all4-1` coefficients replace the old
values in the same two tables. The Rust loop and memory cost are
unchanged. The `dual_*` name in these reports means training in both
formats. Each call still uses **one 128 KiB table pair per profile**.

We froze the choice before labeling the [eighth set of 128 issues](../lab/agent/prospect_cases.json).
After excluding 896 earlier test and 1,166 training issues, only 59
eligible issues still had at least 64 KiB of history before the eight
additions. We kept all 59 and selected 69 of the remaining 106 with
32 to 64 KiB by hash. This decision preceded the counts. The timed
32 all come from the longer group. There were 97 pandas issues,
18 Dask and 13 Pydantic. The same issues occur in both formats.
Shared tools and code across different issues limit generalization.

| What we estimated | JSON WAPE | Literal WAPE |
|---|---:|---:|
| Growth, add bytes ÷ 4 | 20.48% | 18.58% |
| Growth, subtract successive latest one-shot estimates | 62.78% | 61.22% |
| Growth, original rolling | 2.86% | 3.33% |
| Growth, tool rolling | 1.32% | 2.50% |
| Growth, mixed rolling | 1.36% | 2.44% |
| **Growth, latest rolling** | **1.26%** | **1.34%** |
| Final request, sample once with mixed scores | 1.35% | 1.79% |
| **Final request, sample once with latest scores** | **1.38%** | **1.45%** |
| Final request, estimate prefix once then roll | 1.16% | 1.33% |
| Final request, roll from empty | 0.51% | 0.51% |
| Final request, roll from an exact prefix | 0.17% | 0.17% |
| Final request, sampled Tocolo | 0.15% | 0.13% |
| Final request, bytes ÷ 4 | 19.67% | 16.75% |

The growth improvement over original rolling was 56% for JSON and
60% for literal messages. In 10,000 paired resamples of issues the
95% intervals for the error reduction were 1.40–1.79 and 1.76–2.22
percentage points. The prior mixed fit still beat the new fit by
0.03 points for a final JSON sample. The gain on literal messages
was larger. Their growth bias dropped from +1.77% to +0.05%.

| Original JSON history | Issues | JSON growth | Literal growth | JSON final sample | Literal final sample |
|---|---:|---:|---:|---:|---:|
| 32 to under 64 KiB | 69 | 1.30% | 1.35% | 1.46% | 1.46% |
| At least 64 KiB | 59 | 1.23% | 1.34% | 1.33% | 1.45% |

These results meet the [agent accuracy criteria](../lab/agent/PROSPECT.md#prospective-checks).
Each of the five profiles stayed below 1.6% WAPE in both formats
for both rolling growth and the final one-shot sample. All controls
agreed at 11,520 more request boundaries. Both Qwen references again
gave identical IDs. Splitting each update into 64 pieces left all
end-of-turn counts unchanged with every initialization. The
[standalone example check](../lab/agent/check_append.py) matched the
library at all 99,840 tested boundaries across the seventh and eighth
sets, both formats, five profiles and three starting modes.

**Where it fails.** With an exact starting count, one of 4,096
updates per format was underestimated by more than 10%. The largest
update shortfall was 376 tokens. The worst one-shot shortfalls were
3,002 tokens for JSON and 1,646 for literal text. An estimate can
look close on average and still send an oversized request.

| Recheck policy over the budget replay | JSON | Literal |
|---|---:|---:|
| Decisions | 12,407 | 12,830 |
| True crossings | 184 | 187 |
| Missed with exact seed, no reserve | 2 | 1 |
| Exact rechecks with exact seed and 1% reserve | 236 | 242 |
| Missed with exact seed and 1% reserve | 0 | 0 |
| Missed with sampled seed and 1% reserve | 8 | 11 |

The 1% margin has already failed on an earlier panel. Recheck the
actual payload whenever exceeding the limit is unacceptable.

[JSON intervals](../lab/agent/results/prospect/records/intervals.csv) ·
[Literal intervals](../lab/agent/results/prospect/plain/intervals.csv) ·
[JSON by length](../lab/agent/results/prospect/records/strata.csv) ·
[Literal by length](../lab/agent/results/prospect/plain/strata.csv) ·
[JSON decisions](../lab/agent/results/prospect/records/budgets.csv) ·
[Literal decisions](../lab/agent/results/prospect/plain/budgets.csv)

### Does the new table travel well?

We also evaluated 20,403 texts longer than 512 bytes from six older
collections. We removed exact duplicates with calibration and the
earlier domain comparisons. Related passages can occur across sets.
All 102,015 independently recomputed counts agreed with both the
archived labels and full Tocolo. Sampled Tocolo matched the counts
on these texts too. These are additional checks on the frozen tables.
Some of the source collections have informed previous Light research.

| Collection | Texts | Original | Latest | Latest, all five | Worst latest profile | Light v3 | Bytes ÷ 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLQA | 2,972 | 3.80% | 3.44% | 3.40% | 3.57% | 2.32% | 30.20% |
| Multilingual 3 | 2,586 | 3.91% | 3.54% | 3.51% | 3.65% | 2.35% | 30.33% |
| Reading 4 | 3,003 | 3.91% | 3.48% | 3.44% | 3.59% | 2.30% | 30.95% |
| Python and Rust | 399 | 2.19% | 2.08% | 2.05% | 2.24% | 1.23% | 12.23% |
| Scientific text and tools | 6,520 | 3.73% | 3.42% | 3.33% | 3.87% | 2.35% | 20.54% |
| Mixed text and dialogue | 4,923 | 3.51% | 3.13% | 3.14% | 3.47% | 1.63% | 23.73% |

The [summary](../lab/agent/results/prospect/transfer.csv) meets the
broader test on all 30 profile and collection pairs. Across the
four-profile pool the new fit improved WAPE from 3.61% to 3.27%.
Light v3 was still better at 2.04%. Bytes ÷ 4 gave 24.48%. The
[Qwen counts differed](../lab/agent/results/prospect/reference_differences.csv)
on 657 inputs, including one difference of 269 tokens.

There is a real regression in the tail. Underestimates above 10%
rose from 357 to **439 of 81,612** comparisons. Light v3 had 140.
Even with good overall results the [mixed set](../lab/agent/results/prospect/transfer11.csv)
had 7.12% WAPE on 52 premise texts and 5.48% on 217 schemas. The
5% target applies to the tested workload averages. It says little
about one particular schema or language.

## Can the caller skip model selection?

**For the tested range of tokenizers I would still choose a family once.**
A single estimate for the same bytes cannot meet the 5% target on
all these profiles. One piece of extra information does help. If a
caller already knows the correct raw count for the history, it can
estimate the new tokens without naming the target tokenizer.

We [reserved the remaining 93 qualifying issues](../lab/agent/ANCHOR.md)
after excluding 2,190 earlier training and test issues. Each had four
more additions after at least 16 KiB of JSON history. The median
history was 41,413 bytes. Full Tocolo agreed with independent raw
counts at [17,670 request boundaries](../lab/agent/results/anchor/controls.csv)
across 19 profiles and two serializations. This tests shorter histories
than the primary agent experiment.

The [Rust experiment](../lab/agent/anchor.rs) gives these methods the
initial raw count and no model name. **Scaled** averages the GPT,
Gemma and Qwen 4 table cells offline, weighting GPT twice. Sample
the history once and use the ratio of known to estimated tokens
to scale all subsequent growth. **Nearest** instead samples the
history with all three tables, picks the closest estimate and keeps
only that stream. Its initialization costs three samples. A third
method also scales that chosen stream. Each can resume from a
checkpoint without filling the cache with the whole history again.

| Growth method | Profiles ≤5%, JSON | Profiles ≤5%, literal | Worst JSON | Worst literal |
|---|---:|---:|---:|---:|
| Add bytes ÷ 4 | 0/19 | 0/19 | 27.33% | 26.36% |
| Keep prefix bytes per token | 0/19 | 0/19 | 24.14% | 23.57% |
| Shared scores, no scaling | 8/19 | 5/19 | 15.14% | 16.22% |
| Shared, scaled | 16/19 | 17/19 | 6.21% | 7.18% |
| Nearest | 16/19 | 16/19 | 8.15% | 8.81% |
| Nearest, scaled | 18/19 | 17/19 | 6.71% | 8.33% |
| Original tables with family selected | 19/19 | 19/19 | 3.66% | 4.99% |
| Latest five tables with family selected | 5/5 | 5/5 | 1.71% | 1.73% |

The shared scaled scorer passed for all five earlier profiles in both
formats. DeepSeek V3 was the hardest for this approach across all 19.
Choosing the nearest table and scaling it gave a much better median,
2.68% and 2.99%, while raising the worst error. Charging 500 unrelated
tokens to the known prefix in a stress test left **zero of 19** profiles
below 5% on literal additions with the scaled shared table. These
methods depend on matching the exact prefix, including its formatting.

Without either the correct starting count or the model, the
[lower bound](../lab/agent/results/anchor/bound.csv) on the worst growth
error across 19 profiles was 13.11% for JSON and 14.67% for literal
messages. For final requests the respective bounds were 16.44% and
17.47%. They come from comparing Mistral 7B and Command A Plus by
[the triangle inequality](first-pass.md#can-one-answer-serve-every-tokenizer).

[Profile results](../lab/agent/results/anchor/accuracy.csv) ·
[Summary](../lab/agent/results/anchor/summary.csv) ·
[Table choices](../lab/agent/results/anchor/choices.csv)

## Does one training recipe work for 19 profiles?

**Yes for the agent workloads we tested.** Keep one pair of 64 KiB
tables for the selected tokenizer and use it for both formats. The
[training recipe](../lab/agent/FAMILIES.md) reproduced the five earlier
tables byte for byte. We then applied it to 14 more tokenizers without
changing weights, examples or code in the estimator. Each new profile
reduced error on growth and final samples in both formats. For the
14 together, JSON growth error fell from 2.72% to 1.30% and literal
growth error from 3.64% to 1.42%.

This is a test of other tokenizer profiles on the **same** held-out
inputs. We sum errors across all 19 profiles, including ones that share
some reference counts. They are not 19 independent sets of issues.
The [profile map](../lab/agent/results/families/training.csv) includes
Llama 3.1, DeepSeek V3, Mistral, Kimi, GLM, MiniMax and Command among
others. The figures below cover 128 issues and 1,024 additions per
profile in each format.

| Metric across 19 profiles | JSON | Literal |
|---|---:|---:|
| Growth from adding bytes ÷ 4 | 19.90% | 17.72% |
| Growth with the original rolling table | 2.73% | 3.53% |
| **Growth with the new rolling table** | **1.28%** | **1.40%** |
| Worst profile on growth | 1.49% | 1.59% |
| Final total after starting from the correct count | 0.17% | 0.19% |
| Final total sampled once with the original table | 2.52% | 3.23% |
| **Final total sampled once with the new table** | **1.39%** | **1.43%** |
| Worst profile on the new sample | 1.49% | 1.58% |

Across the 19,456 growth estimates per format, shortfalls over 10%
fell from eight to three for JSON and rose from three to seven for
literal messages. The largest shortfalls on one addition were 439
and 480 tokens. The largest shortfalls on a one-shot sample reached
3,132 and 2,278 tokens despite no shortfalls over 10%. On the shorter
93-issue set above the new table also reduced growth WAPE from 3.05%
to 1.52% for JSON and from 3.46% to 1.61% for literal text.

Full Tocolo and its stream agreed with the references at all 43,776
primary and 17,670 shorter-history boundaries. Full Tocolo also
matched on all 387,657 comparisons in the six text collections. Of
2,483,414 separate *training* counts, three differed by at most eleven
tokens for Qwen 3.5. Registering the seven extra audio markers used by
full Tocolo resolved those discrepancies in an independent recount.
The original training labels were retained. The Rust examples matched
1,900 checks across the 19 profiles.

### Which non-agent inputs still need work?

The updated fit reduced WAPE for each of the 114 profile and collection
pairs. **112 of 114** came in below 5%. In the scientific and tool
collection, Mistral Small 4 improved from 6.02% to 5.39% and Mistral
Small 3.1 from 6.21% to 5.43%. Most of this collection consists of
scientific abstracts. The two profiles overcounted by 5.68% and 5.77%
in aggregate on those 5,082 texts. Both stayed under 3.6% WAPE on each
of the three tool subgroups.

Across all six collections WAPE went from 3.30% to 2.97%. Bytes ÷ 4
gave 22.95%. **Undercounts over 10% increased** from 1,138 to 1,511
out of 387,657 estimates. The corresponding count for bytes ÷ 4 was
52,057. Chinese passages accounted for 163 of the net increase of
373 and scientific abstracts another 81. The largest single shortfall
for the new table was 308 tokens. This is a reason to test estimates
on the actual language and content mix before using them for pruning.

[Summary and worst profiles](../lab/agent/results/families/summary.csv) ·
[Individual profiles](../lab/agent/results/families/accuracy.csv) ·
[Language and content breakdown](../lab/agent/results/families/groups.csv)

## Would this work for a search agent?

**The results transfer, with less room to spare.** On
[OpenSeeker search histories](https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data)
the worst individual profile reached **4.98% WAPE** on final literal
requests. Each of the 19 profiles stayed within 5% on the two primary
tasks in both formats. The error on new text roughly doubled compared
with coding agents.

We [froze the test](../lab/agent/SEARCH.md) for a different agent and
source. None of the search examples were used for calibration. One
converted shard had 345 distinct questions, with 269 long enough.
We picked 128 by hash and replayed eight additions each. Median JSON
history was 214,856 bytes, the median addition 4,924 bytes and the
largest resulting request 1,181,712 bytes. These inputs include all
explicit message content. The two formats represent the same questions.

| What the caller wants to know | JSON WAPE | Literal WAPE |
|---|---:|---:|
| Growth from bytes ÷ 4 per addition | 23.64% | 22.28% |
| Growth by subtracting successive full Tocolo samples | 87.69% | 87.45% |
| Growth by subtracting successive new Pair128 samples | 99.56% | 94.86% |
| Growth with original rolling Pair128 | 3.02% | 3.62% |
| **Growth with updated rolling Pair128** | **2.79%** | **3.28%** |
| Growth with Light v3 stream | 1.80% | 1.67% |
| Final total, known start then updated Pair128 | 0.34% | 0.42% |
| Final total, sampled start then updated Pair128 | 2.82% | 3.20% |
| Final total sampled once with original Pair128 | 2.81% | 3.38% |
| **Final total sampled once with updated Pair128** | **2.61%** | **3.07%** |
| Final total sampled once with full Tocolo | 1.25% | 1.29% |
| Final total from bytes ÷ 4 | 23.48% | 21.93% |

The updated scores improved on the originals by 0.23 percentage points
for JSON growth (paired 95% interval 0.18–0.28) and 0.34 points for
literal growth (0.28–0.39). This resamples questions, keeping all
turns and profiles together. Kimi K2.6 was the most difficult profile
for both primary tasks and both formats. The reference uses
[the same piece boundaries as earlier Kimi tests](first-pass.md#accuracy-across-families).
At a **sampled start** its final totals reached 5.05% and 5.24%.
A start supplied exactly once had a large advantage here. Full Tocolo
and its stream matched independent counts at all 43,776 boundaries.
For the five earlier profiles, Tokenizers 1.0.0 also matched the
independent ID hashes at all 11,520 boundaries.

There were 12 shortfalls over 10% for JSON additions and two for
literal additions among 19,456 estimates per format. The original
scores had six and zero. No growth shortfall with the updated scores
reached 512 tokens. The one-shot estimator underestimated final totals
by as many as **11,026** and **8,712** tokens, even though those
shortfalls were under 10%.

In 26,342 JSON decisions and 27,448 literal decisions there were 753
and 764 actual budget crossings. Given an exact starting count, a 1%
reserve triggered 1,078 and 1,104 exact rechecks and missed none in
this sample. With an estimated starting count the same policy missed
18 and 10. This diagnostic counts each profile and budget separately.
The [earlier replay](#estimating-what-changed) already gives examples
of missed crossings even with an exact starting count.

[Request lengths](../lab/agent/search_cases.json) ·
[Control checks](../lab/agent/results/search/controls.csv) ·
[Errors by profile](../lab/agent/results/search/accuracy.csv) ·
[Paired intervals](../lab/agent/results/search/intervals.csv) ·
[Budget decisions](../lab/agent/results/search/budgets.csv)

## Can different training reduce the worst misses?

We tried to fix the undercounts without adding any per-call work.
[The plan](../lab/agent/TAIL.md) used two independent changes. One
added 1,581 computer science abstracts and 2,401 Chinese passages.
The other increased the weight of training examples underestimated
by more than 5% and more than four tokens. Each fit still used the
original 128 KiB layout and one table pair per profile.

**None of the eight alternatives passed the development test.**
We had required at least 20% fewer large shortfalls on six earlier
text collections while keeping average errors low, and no more than
10% growth in large overestimates. Both directions matter. A generous
estimate can make an agent discard useful text.

| Fit on the earlier six collections | WAPE | Worst profile and collection | Pairs ≤5% | Under by >10% | Over by >10% |
|---|---:|---:|---:|---:|---:|
| Original | 3.30% | 6.21% | 109/114 | 1,138 | 22,461 |
| Dual-format fit | 2.97% | 5.43% | 112/114 | 1,511 | 15,385 |
| Extra texts at unit weight | 2.87% | 4.96% | 114/114 | 1,604 | 13,202 |
| Extra texts at 4× weight | 2.85% | 4.87% | 114/114 | 1,729 | 12,939 |
| Extra texts, 16× on shortfalls | 3.38% | 6.06% | 109/114 | 1,060 | 25,046 |

Each row has 387,657 estimates. Under [the stated fallback rule](../lab/agent/TAIL.md#development-screen)
the unit-weight fit (`w1-b1`) qualified for a further diagnostic.
We [recorded that choice](../lab/agent/tail_choice.json) before
counting any of the new test requests. The previous dual-format fit
is `w0-b1` here. All 19 control files reproduced exactly.

### Independent results

The new calibration met the **independent** average-error targets,
including for Kimi. Across 1,103 Chinese passages and 2,048 recent
ACL abstracts, all 38 profile and collection pairs stayed below 5%,
up from 32 with the dual-format fit. The extra-text fit reduced
total WAPE on those inputs from 3.86% to 3.12%. Its largest individual
profile and collection result was 4.45%. On the 128 other search
questions, all 19 profiles passed for each format and both metrics.
These are from the same shard as the first search check.

| Test, 19 profiles together | Dual-format | Extra texts | Reduction in points, 95% interval |
|---|---:|---:|---:|
| Chinese reading passages | 4.16% | 3.19% | 0.88–1.07 |
| Academic abstracts | 3.53% | 3.04% | 0.45–0.52 |
| JSON search growth | 3.00% | 2.55% | 0.32–0.57 |
| Literal search growth | 3.47% | 3.00% | 0.34–0.60 |
| Final JSON request sampled once | 2.65% | 2.17% | 0.37–0.59 |
| Final literal request sampled once | 3.27% | 2.80% | 0.35–0.59 |

Each interval uses 10,000 paired resamples by text or question.
We checked 59,869 document counts against full Tocolo. Full and
streamed counts also matched the new search references at 43,776
request boundaries. The article splits come from
[CMRC 2018](https://huggingface.co/datasets/hfl/cmrc2018) and
[the ACL abstracts collection](https://huggingface.co/datasets/ymoslem/acl-abstracts).
The calibration included CMRC training passages and abstracts from
[CSAbstruct](https://huggingface.co/datasets/allenai/csabstruct).
We excluded exact repeats. Related passages or abstracts can still
share vocabulary and subject matter.

Large undercounts on the two document sets fell from 604 to 484.
By source the story differs. There were 148 fewer among Chinese
passages and 28 more among the abstracts. Large overcounts fell from
2,336 to 904. On the search updates, the count of shortfalls over
10% stayed at nine for JSON and six for literal. For sampled final
JSON requests there were **288 undercounts of at least 512 tokens**,
up from 241. The largest went from 7,093 tokens to 9,128.

**Keep the two fits in the lab.** For search previews the extra
training data look promising. Extra weight on the hardest training
examples led to more large overcounts. Neither change solves the
problem of protecting a hard limit. There is no additional computation
per estimate for these weight changes. We have not timed the new
coefficients on these inputs.

[Development screen](../lab/agent/results/tail/screen.csv) ·
[Held-out summary](../lab/agent/results/tail/summary.csv) ·
[By tokenizer](../lab/agent/results/tail/test.csv) ·
[Paired differences](../lab/agent/results/tail/intervals.csv)

## Can previous counts correct a later estimate?

**On search traffic, yes.** If an application already receives a
trustworthy prompt count after each turn, the difference between two
reports can calibrate later updates. The [small Rust experiment](../lab/agent/feedback.rs)
stores two original counts and a multiplier. It does not read any
additional input text. This is an optional experiment outside the
library. It needs more information than an ordinary Light call.

Start with a multiplier of one. After a turn completes, compute growth
since the first request using both the rolling estimator and the reported
counts. Scale the next estimated change by
`(reported growth + 1024) / (estimated growth + 1024)`.
Keep the multiplier between 0.875 and 1.125. The 1,024-token allowance
limits how much a small first tool result can influence later ones.
It does not count towards the returned estimate. Preview as many
candidates as needed and update only from the committed branch. Reset
both the stream and correction when the prefix or model changes.

| New token WAPE across 19 profiles | Original JSON | With reports | Original literal | With reports |
|---|---:|---:|---:|---:|
| Coding, 128 issues | 1.28% | 1.28% | 1.40% | 1.34% |
| Coding, 93 shorter histories | 1.52% | 1.51% | 1.61% | 1.62% |
| Search, first 128 questions | 2.79% | 2.05% | 3.28% | 2.22% |
| Search, next 128 questions | 3.00% | 2.19% | 3.47% | 2.32% |

Here all columns use the dual-format table. Each prediction precedes
the report for that turn. The [replay](../lab/agent/FEEDBACK.md)
is exploratory, using earlier panels. All four search improvements
had paired 95% intervals excluding zero. All four coding intervals
included zero. On the second search set, the extra-text fit with
feedback reached 1.98% and 2.11%. Applying the same idea with wider
limits to bytes ÷ 4 still left 10.49–11.06% error on search growth.
A separate integer implementation reproduced 2,037,408 forecasts.

Two limitations matter.

* A constant offset of 500 tokens in **every** report cancels exactly.
  Adding 500 partway through, as might happen when introducing extra
  context, produced 5.49–5.92% search error and 7.03–7.21% on the
  longer coding set. The intended prediction target was raw text.
  Changing overhead can corrupt the correction.
* On the search panels, with a fresh correct previous count and zero
  reserve, the corrected estimator missed **24 of 3,093** crossings
  versus eight without correction. It triggered 3,116 exact checks
  versus 3,171 in 106,244 decisions. Reducing the earlier positive
  bias improved WAPE while making some overflows harder to detect.
  Use the exact counter for admission to a strict budget.

[Growth, later turns and net changes](../lab/agent/results/feedback/errors.csv) ·
[Budget replays](../lab/agent/results/feedback/budgets.csv)

## When would an agent skip Light altogether?

**A length check can answer most preliminary budget questions.**
Suppose the previous request's exact raw count is available, the
history is unchanged and the caller only wants to know whether the new
text is getting close to the limit. In [this replay](../lab/agent/HEADROOM.md)
the number of new UTF-8 bytes was at most the remaining token budget
in **94.1%** of decisions. Checking a stored length takes no scan.
This shortcut is a heuristic. Tokenization, normalization, changes at
a join and provider-specific charges can all affect whether text fits.

We tried calling Light only for the other 5.9%. Start with the previous
count, use `resume` to read up to three bytes of the old history and
estimate the new addition. Ask full Tocolo to check the request when
that estimate exceeds 90% of the remaining space. This 10% allowance
scales with available space, so near a limit it can be much smaller
than 1% of the whole context.

| Decision rule | Light calls | Exact rechecks | Missed crossings |
|---|---:|---:|---:|
| Check every request | 0 | 278,019 | 0 |
| Check when new bytes exceed space | 0 | 16,389 | 0 |
| Compare half the bytes with space | 0 | 8,564 | 2 |
| Compare a quarter of the bytes with space | 0 | 4,419 | 912 |
| Light alone, no allowance | 278,019 | 5,359 | 19 |
| Light with 1% of the whole budget reserved | 278,019 | 7,161 | 0 |
| Light with 10% of remaining space reserved | 278,019 | 5,912 | 0 |
| **New bytes first, then Light with 10% reserved** | **16,389** | **5,912** | **0** |

The replay used 477 histories in two formats across 19 profiles,
with 5,280 true crossings at the four selected limits. Each decision
starts with the correct previous count. An application would have
to get that information somewhere, for example from a completed
request. We measured neither its cost nor how accurately an API
reports it. The alternatives apply to decisions on candidate text
that might never be sent.

* On coding updates the combined rule cut rechecks from 7,036 to
  2,425. On search it cut them from 9,353 to 3,487. Both met our
  goal of halving rechecks in this replay.
* With a stateless exact fallback, the input to full recounts fell
  from 2.35 GB to 858 MB. Light saw 113 MB of new text. Maintaining
  the exact stream through every turn is a different option, which
  needs to process only the additions after initialization. These
  byte volumes alone cannot establish a speedup.
* On **130,872** profile and addition pairs, [starting fresh](../lab/agent/headroom.rs)
  changed 28,177 growth estimates by one token compared with the
  continuing state. The others were identical. The continuing stream
  retains fractional scores which the rounded seed drops.

**The four limits hide failures.** For each candidate, try every
integer amount of remaining space. Count how often some value would
cause an overflow to pass. With the combined rule this was possible
on **52 additions**, by up to 798 tokens. With a 5% allowance in
place of 10% on every Light call, it was possible on 1,331. The
byte-length check alone had no such cases in these data. This is an
exploratory test on earlier panels. Zero misses offers no guarantee.
Use exact counting when a missed overflow matters.

[Calls and payloads by limit](../lab/agent/results/headroom/budgets.csv) ·
[All possible remaining budgets](../lab/agent/results/headroom/windows.csv)

## Does a fast update make the whole interaction faster?

**It depends on the first count.** We measured the [original
coefficients](../lab/agent/results/times.csv) on the first 32 coding
histories. The middle history started with about 86 KB and a typical
update added 2,601 bytes. Results below are medians of 11 first-pass
averages, with 256 updates or 32 final requests per rotation. We
checked accuracy on those same histories. Larger accuracy panels
elsewhere on this page include different requests.

### Starting a new session

| GPT-5.5, history and eight additions | Time per session | Growth error | Running total error |
|---|---:|---:|---:|
| Full Tocolo exact stream | 340 µs | 0% | 0% |
| Get exact count with Tocolo, then Light | 228 µs | 2.20% | 0.16% |
| Light reads every byte of the history and additions | 23.4 µs | 2.20% | 1.67% |
| Light samples the history and reads every addition | 10.9 µs | 2.20% | 1.98% |

The time column includes prefix work. We add the cost of an exact
prefix count when it would be needed, using the same rotation's
Tocolo measurement. All counters have already been constructed.
The last column measures running totals after all individual
updates. A good starting count reduces errors in those totals
without improving the estimate of a new tool response.

Across the five profiles, paying to get an exact starting count left
**1.47–1.63×** speed over Tocolo's stream. Estimating it instead gave
**29.4–32.9×**. That choice pushed Gemma 4 running error to 5.27%,
even though growth error remained below 4% in every profile.
If exact counts are required and the initial text needs processing
anyway, start the full stream and keep it.

### After the history is ready

| GPT-5.5, each additional turn | Time | Process energy | Growth error |
|---|---:|---:|---:|
| Recount the request with full Tocolo | 198 µs | 2,411 µJ | 0% |
| Recount with sampled Tocolo | 135 µs | 1,688 µJ | 31.34% |
| Maintain full Tocolo's exact stream | 16.5 µs | 58.4 µJ | 0% |
| Encode only the addition with Tokenizers 1.0 | 12.3 µs | 75.7 µJ | 0% here |
| Light v3 stream | 3.95 µs | 13.6 µJ | 4.20% |
| Recompute a new Pair128 sample | 3.27 µs | 11.2 µJ | 61.89% |
| **Rolling Pair128 with a known starting count** | **0.652 µs** | **1.92 µJ** | **2.20%** |
| Add bytes ÷ 4 | 0.0049 µs | 0.037 µJ | 14.96% |

A rolling update took **0.61–0.70 µs** across five profiles, giving
25.1–26.1× speed and 29–47× lower estimated process energy than a
full exact stream. Complete additions happened to tokenize cleanly
on their own here. [Splitting additions into smaller pieces](#estimating-what-changed)
breaks that assumption. A new sample of the whole context is a poor
way to measure changes, for either sampled counter.

### One final request

On the same GPT-5.5 histories, initialized counters saw each final
request for the first time. Tokenizers 1.0 took 405 µs to produce
IDs. Full Tocolo took 255 µs to count and sampled Tocolo took 179 µs
with 0.46% error. Pair128 took 7.72 µs with 1.86% error. It exceeded
30× speed against exact counting on all five profiles, but **Gemma 4
missed the joint target** at 5.011% weighted error. Counting Unicode
scalars and dividing by four cost 5.62 µs with 13.84% error. Reading
a stored UTF-8 byte length and dividing by four cost just 2.6 ns
with 13.79% error.

The empty-command measurement on the byte shortcut was 0.026 µJ per
update, close to the raw reading. Keep energy estimates near this floor
in perspective. For longer requests Tocolo can do work in parallel.
On GPT-5.5 its 255 µs wall time involved 807 µs of CPU time and
2,195 µJ. Tokenizers used 405 µs of CPU time and 2,685 µJ. These are
macOS estimates for the process, including all its threads and the
measurement interface. Wall time excludes the interface.

[Procedure](../lab/agent/README.md#timing) ·
[CPU checks for these 110 rotations](../lab/agent/results/guard.csv)

## How fast are the new scores on held-out issues?

**Both main methods beat the 10× speed and 5% error targets on all
five profiles.** We timed the [new scores](#one-table-for-both-formats)
on the first 32 eligible histories with at least 64 KiB of starting
text from the eighth coding panel. The median prefix was 83,850 bytes,
the median addition 1,360 bytes and the median final request 104,406
bytes. This is compact JSON. The two Qwen rows share exact answers
here but can differ in cost and estimates.

| Tokenizer | Light per update | Exact stream | Growth WAPE | Light on final request | Full exact | Final WAPE |
|---|---:|---:|---:|---:|---:|---:|
| GPT-5.5 | 483 ns | 11.67 µs | 1.44% | 6.02 µs | 194.57 µs | 1.22% |
| Gemma 4 | 489 ns | 10.32 µs | 1.02% | 5.73 µs | 160.64 µs | 1.41% |
| Llama 4 | 481 ns | 10.93 µs | 1.51% | 6.16 µs | 163.02 µs | 1.28% |
| Qwen 3.5 | 483 ns | 11.19 µs | 1.10% | 5.56 µs | 170.78 µs | 1.44% |
| Qwen 4 | 408 ns | 11.62 µs | 1.12% | 5.86 µs | 191.53 µs | 1.43% |

Each row covers the same 256 additions and 32 final requests. Both
update counters already have state. For a final request each reads
the complete input or samples it once with an initialized counter.
Each entry is the median of 11 first-pass averages. The exact stream
uses 21.1–28.5 times the **elapsed time** and 23.4–47.4 times the
**process energy** of rolling Pair128. For a final count the ratios
are 26.4–32.7 and 151–234, respectively. The exact counter can work on
multiple cores. Even the slowest relative result in a single rotation
was above 14× on both tasks.

### What if the first count is missing?

| GPT-5.5, starting history plus eight updates | Time | Process energy | Running total WAPE |
|---|---:|---:|---:|
| Full Tocolo exact stream | 258.5 µs | 1,727 µJ | 0% |
| Exact initial count, then Light | 173.6 µs | 1,355 µJ | 0.11% |
| Read every byte with Light, beginning at byte zero | 18.0 µs | 55.6 µJ | 0.65% |
| Sample the history once, then update with Light | 8.88 µs | 18.2 µJ | 1.16% |

**If you need to estimate the first count, sample the history once.**
This saved 23.0–29.4× in elapsed time versus the exact stream across
the five profiles. For a closer estimate, reading every byte of the
prefix once with Light still gave 11.7–14.5×. Paying separately to
get an exact prefix brought the speed advantage down to 1.38–1.58×.
If you know that count already, resuming on GPT-5.5 took about 21 ns
per history in this batch.

These figures exclude reading model files and constructing counters.
In the final-request workers on GPT-5.5 the median setup time for
Light, including reading the pack, was 80 µs. It was 12.4 ms for
full Tocolo and 325 ms for Tokenizers.
Setup happens once per process in the experiment. Files may already
be in the OS cache. A one-off program can spend much more time loading
the tokenizer than counting.

### Other options on the same requests

| GPT-5.5, one final request | Time | Process energy | WAPE |
|---|---:|---:|---:|
| Hugging Face Tokenizers 1.0, output IDs | 279.52 µs | 1,968 µJ | 0% |
| Full Tocolo, count only | 194.57 µs | 1,449 µJ | 0% |
| Full Tocolo, sampled | 171.98 µs | 1,438 µJ | 0.16% |
| New Light, read all pairs | 17.53 µs | 55.3 µJ | 0.63% |
| **New Light, variable sample** | **6.02 µs** | **9.01 µJ** | **1.22%** |
| New Light, fixed 4 KiB | 3.63 µs | 5.82 µJ | 2.05% |
| New Light, fixed 2 KiB | 2.31 µs | 2.74 µJ | 3.32% |
| Count Unicode scalars and divide by four | 4.36 µs | 14.34 µJ | 15.24% |
| Read UTF-8 length and divide by four | 2.6 ns | 0.23 µJ | 15.23% |

The empty-command energy for the last row was also 0.23 µJ. Its
incremental cost is too small for this measurement. The common
phrase “characters divided by four” can describe two very different
operations. Reading the length of a Rust `str` is constant time.
Counting Unicode scalars requires scanning the text.

Full Tocolo's sampled count gave only 1.09–1.15× speed over regular.
Only four final requests exceeded 128 KiB. By comparison Light with
its variable sample gave 24.1–29.9× versus sampled Tocolo. The
[Tokenizers 1.0 call](../lab/agent/replay.rs) writes every ID to a
reusable buffer. It took 273–280 µs on Llama and GPT, 2.51 ms for the
Qwen profiles and 3.36 ms for Gemma. A counting-only result cannot
replace these IDs. Encoding whole additions separately happened to
give the right counts in all 256 cases per profile, with [other
results at smaller write sizes](#estimating-what-changed).

Across profiles the 2 KiB and 4 KiB fixed samples saved 61% and 30% median time versus
the variable sample. On updates, capping new inputs at 2 KiB or 4 KiB
saved only 11% and 18% respectively, while increasing growth error.
Keep full coverage for the stream. The result should survive a change
to the boundaries between writes.

**What did training improve?** The original scores on this same
GPT-5.5 subset gave 2.64% growth error and 2.01% final error. The
new table gave 1.44% and 1.22%. The arithmetic and addresses read
did not change. The old and new streams spent about 10,170 instructions
per update. Median times still differed, with 407 ns versus 483 ns
for GPT-5.5. Treat small speed differences between the tables cautiously.
No core placement or CPU frequency was fixed.

[Matched errors](../lab/agent/results/prospect/records/timed_errors.csv) ·
[All costs and ratios](../lab/agent/results/prospect/records/times.csv) ·
[Load and coverage](../lab/agent/results/prospect/records/guard.csv)

## Can we cap the work at two or four KiB?

**For coding previews the fixed samples are promising. For search
they miss our accuracy target.** We [tested all three caps](../lab/agent/DECISIONS.md#could-we-use-a-fixed-sample-for-large-requests)
with the new scores. Each of 477 histories yielded a final request in
two formats. We counted those 954 texts separately for each of 19
profiles. The 152 comparisons below are four panels × two formats ×
19 tokenizers. Each WAPE is for one panel, format and tokenizer.

| Sample for a final request | Comparisons ≤5% | Worst WAPE | Under by >10% out of 18,126 | Largest shortfall |
|---|---:|---:|---:|---:|
| Current variable size | 151 / 152 | 5.18% | 0 | 11,026 |
| Fixed 4 KiB | 140 / 152 | 5.77% | 1 | 16,334 |
| Fixed 2 KiB | 125 / 152 | 6.27% | 68 | 21,785 |
| Fixed 1 KiB | 104 / 152 | 7.44% | 364 | 28,449 |

Both 2 and 4 KiB passed all 76 coding comparisons. On the first set of
search histories with literal bodies only **9 of 19** profiles stayed
within 5% with 2 KiB. The variable sample met the target there for
19 of 19. On the second literal set Kimi K2.6 missed even with the
variable sample. The average is sensitive to the text source and the
profile. The large absolute misses also matter when planning budgets.

The existing variable sample remains the better general candidate.
The fixed variant uses a different sampling pattern. We cannot attribute
the whole difference to sample size. The timing above is for the
coding subset. This comparison adds accuracy results only.

[By panel and format](../lab/agent/results/fixed/summary.csv) ·
[By profile](../lab/agent/results/fixed/accuracy.csv)

## Does full Tocolo catch up by sampling longer requests?

**It closes some of the gap.** In the [earlier 32-turn study](#can-one-set-of-scores-handle-coding-agents-better)
we timed the first 32 held-out issues with the first fit for tool
results (`floor-all-4`). This panel has a median final request of
180,785 bytes, with **29 of 32 above 128 KiB**. Sampled Tocolo was
2.71–2.89× faster than its regular exact count across the five
profiles. The sample did less for the shorter eight-turn panel.
The panels differ in content, too.

| Method | Time per final request | WAPE on timed requests | Median time saved vs fitted variable sample |
|---|---:|---:|---:|
| Full Tocolo, exact | 259–308 µs | 0% | — |
| Full Tocolo, sampled | 90–106 µs | 1.07% | — |
| Fitted Pair128, variable | 8.04–9.27 µs | 1.05% | — |
| Fixed 4 KiB | 3.57–3.80 µs | 2.22% | 59% |
| Fixed 2 KiB | 1.83–2.18 µs | 2.73% | 77% |
| Fixed 1 KiB | 1.08–1.30 µs | 3.99% | 88% |

Times are the range of five profile medians. WAPE pools the four
distinct references. The fitted variable sample was 29.0–38.3×
faster than full exact counting. For these longer requests the
2 KiB variant was 122–169× faster than exact. It saved 83% of the
variable sample's median process energy. Unlike the 1 KiB alternative
it met the [earlier coding test](../lab/agent/ADAPT.md#sampling-and-validation-plan)
for undercounts over 10% in each group. The [transfer results](#can-we-cap-the-work-at-two-or-four-kib)
show the cost of relying on coding traffic alone.

On 1,024 additions with a median size of 1,883 bytes, the fitted
stream took 557–616 ns and 1.55–1.70 µJ per turn. Full Tocolo's
exact stream took 13.2–14.3 µs and 50.8–83.0 µJ. The growth WAPE
was 1.23% for the fitted stream versus 2.76% before the training
change. Median relative time increased 7.0% and estimated energy
fell 3.6%. For whole requests these changes were −6.1% and +3.3%.
Both comparisons met the predeclared 10% tolerance.

Capping each complete addition at 2 KiB saved 26% time and 37%
energy versus the fitted stream. The growth error rose to 2.54%.
This cleared the coding criteria for **complete** turns but the
time saving did not reproduce on the eight-turn panel with shorter
additions and updated coefficients. There is little reason to add
a split-sensitive rule to the streaming API.

Over the initial history and all 32 updates, speed over the full
stream was 3.04–3.41× with an exact starting count charged,
17.9–19.9× reading every byte with Light or 24.5–29.3× with a
sampled start. Every timed profile met the target for growth
after initialization. When limiting the analysis to rotations
with at most 10% background load, only one of five profiles had
three qualifying rotations for updates. The lowest observed
individual fitted-stream speed ratio in the main run was 17.9×.

[Timing and energy](../lab/agent/results/adapt32/times.csv) ·
[Corresponding errors](../lab/agent/results/adapt32/timed_errors.csv) ·
[CPU checks](../lab/agent/results/adapt32/guard.csv)

## Do fewer budget checks actually save time?

**If an exact stream is already available, keep it.** Checking byte
length, using Light only if needed and calling `fits` on the whole
request near a limit beat a maintained exact stream on both time and
energy in only **four of ten** workload and profile comparisons.
The policy did beat the simpler byte check with the same full-request
fallback every time. These are results for a yes/no question. A
preview that returns a number solves a different problem.

We [selected](../lab/agent/DECISIONS.md) compact JSON turns with a
32,768-token limit on the coding panel and 65,536 on the first search
panel after inspecting the earlier budget frequencies. For each profile
we included updates whose prior request still fit. We gave the exact
stream its existing state. We gave other methods the correct prior
count on every turn. If obtaining those counts requires repeated
tokenization, charge that too. The policies with fallback still
need a full tokenizer.

| GPT-5.5, average cost per decision | Coding time | Coding energy | Search time | Search energy |
|---|---:|---:|---:|---:|
| Full `fits` on every request | 336 µs | 2,213 µJ | 2,457 µs | 15,899 µJ |
| Exact stream ready to continue | 10.76 µs | 45.4 µJ | 87.78 µs | 572.2 µJ |
| Check length, then full `fits` | 39.41 µs | 167.6 µJ | 231.35 µs | 1,399.1 µJ |
| Check length, Light, then full `fits` | 9.72 µs | 41.2 µJ | 91.05 µs | 487.5 µJ |
| Check length, then `fits` on new text | 4.55 µs | 13.6 µJ | 9.20 µs | 35.6 µJ |
| Check length, Light, then `fits` on new text | 1.05 µs | 3.3 µJ | 3.69 µs | 12.8 µJ |

Each value is the median of 11 first-pass averages. These include the
actual verification work on flagged turns. They exclude counter setup
and initial stream preparation. For coding, preparing the exact stream
once per history cost 155–168 µs across the five profiles. For search
it cost 350–871 µs. All trial orders and the [110 retained rotations](../lab/agent/results/decisions/guard.csv)
passed the CPU and coverage checks.

* In 4,315 coding decisions there were 80 actual overflows. In 2,364
  search decisions there were 49. Comparing bytes divided by four
  with remaining space and verifying the rest missed **29 of 129**.
  Light without a margin missed one.
* The combined policy checked length first, called Light on 494 of
  the 6,679 decisions and requested 147 whole-input verifications
  when the new estimate exceeded 90% of the remaining space. It
  missed none here. Using only the length check would have required
  494 whole-input verifications. Adding Light sped this up by
  2.64–4.06× on coding and 2.47–3.07× on search.
* Versus the exact stream the combined policy gave median speed ratios
  of **0.99× and 0.96×** across profiles. Requiring at most 10%
  background CPU load kept at least three rotations for each comparison
  and gave medians of 0.99× and 1.00×. The cost of occasionally
  revisiting the whole history erased most of the saving.
* **If new text can be counted separately**, the same combined rule
  with verification just on that addition was 3.45–4.31× faster
  on coding and 2.49–4.60× faster on search than checking length
  and then verifying the addition directly. The two stages used
  20.6–36.0% of the simpler method's estimated energy.

We independently encoded each complete addition and found no difference
from the true change in these 6,679 cases. These were complete turns
with a consistent JSON separator. Counting arbitrary fragments
independently can change the answer. Even on complete turns the
[all-threshold check](#when-would-an-agent-skip-light-altogether)
shows the risk of accepting unchecked estimates. This is evidence for
fast previews on these inputs. A strict limit still warrants an
exact count of the actual request.

[Measured costs by profile](../lab/agent/results/decisions/times.csv) ·
[Decisions, checks and missed overflows](../lab/agent/results/decisions/paths.csv) ·
[Rust implementation](../lab/agent/decision.rs)

## What does one long request cost in Rust?

We [linked the retained counter](../lab/agent/REQUEST.md) with
the `all4-1` coefficients and timed three more sets of 32 final
requests. The median sizes were 66 kB of coding JSON, 270 kB of
search with literal message bodies and 328 kB of search JSON.
We had already measured accuracy on these histories. The four
timed profiles were GPT-5.5, Gemma 4, Llama 4 and Qwen 4.
[All 384 lengths](../lab/agent/results/request/accuracy.csv)
from full Tocolo agreed with the independent reference and with
Tokenizers 1.0.0. Tokenizers also produces the token IDs.

This comparison uses native Rust with initialized counters on an
Apple M5 Max. It excludes creating the strings, reading the model
data and calling through a binding. Light used one caller. Full
Tocolo could use the same four-worker Rayon pool as in the size
study. We used the original sampled loop. The [faster experimental
read orders](first-pass.md#can-we-reduce-the-cost-of-fetching-the-samples)
remain separate checkpoints.

### First traversal with an initialized counter

**Pair128 met both goals in 12 of 12 comparisons.** We required
at least 10× the speed of exact Tocolo and at most 5% weighted
absolute error on the same profile and workload. Each row
describes the same 32 requests under four tokenizer profiles.
For each profile, take the median of 12 independent process timings
and divide the comparison method's time by Light's time. The range
in each column spans the four resulting values. Times are averages
per request within each traversal. Errors are measured on these
same requests.

| Workload | Light time | Light weighted error | Speed vs full Tocolo | Speed vs sampled Tocolo |
|---|---:|---:|---:|---:|
| Coding JSON | 2.46–2.65 µs | 1.53–1.61% | 68–77× | 67–81× |
| Search with literal results | 12.02–12.97 µs | 2.28–3.40% | 63–158× | 19–41× |
| Search JSON | 10.63–12.80 µs | 2.04–3.29% | 74–199× | 20–47× |

**Individual errors matter.** Pooling all four profiles and all
96 requests gives 2.68% weighted absolute error. That sums 775,435
absolute token errors over 28,932,688 reference tokens. All 128
coding estimates were within 5%. Of 256 search estimates, **46
missed by more than 5%**, including one by more than 10%.
Across these inputs the worst undercount was 6,957 tokens and the
worst overcount 15,083. The profiles share the same texts. Use full
Tocolo to decide whether a request will actually fit.

**The sampler in full Tocolo** returned exact counts for all 32
coding requests per profile. It ran at 0.96–1.09× the speed of
regular Tocolo there. For search, it fell back to exact counting
on just 5 of the 64 requests per profile. It then ran 3.34–4.22×
as fast as the full count and missed by more than 5% in only four
of the 256 search comparisons. Pooled error over all requests
was 1.24%.

**Hugging Face Tokenizers 1.0.0** used ordinary text and a reusable
output buffer. It took 173 µs for the GPT-5.5 coding requests and
175 µs for Llama 4, a little faster than full Tocolo's 193 and 179 µs.
On the same texts Gemma 4 and Qwen 4 took 2.04 and 1.51 ms with
Tokenizers. On search it took 2.40–6.19 ms and full Tocolo took
0.75–2.11 ms. Use a tokenizer if the caller needs IDs.

**Dividing by four** depends on what the caller already has.
Reading the stored UTF-8 length and dividing by four took
0.69–1.09 ns per call as batched throughput. This gave 20.53%
pooled error. Counting Unicode scalar values and dividing by four
took about 2.48 µs for coding and 9.95–10.87 µs for search. That
is close to Light's cost on these inputs. It gave 51.18% pooled
error, with errors on every search request above 5% across all
profiles. Both rules round up.

### How much energy did a count use?

The table gives the macOS estimate of process energy per request,
in microjoules. One microjoule is one millionth of a joule. It
covers all the worker threads plus the measurement exchange.
Treat these as local estimates. They exclude setup and do not
measure energy at the wall.

| Workload | Light | Full Tocolo | Sampled Tocolo | Count scalars and divide by four |
|---|---:|---:|---:|---:|
| Coding JSON | 7.34–8.37 | 916–1,551 | 938–1,542 | 9.84–10.02 |
| Search with literal results | 27.01–27.50 | 14,610–36,310 | 3,988–8,994 | 55.92–57.72 |
| Search JSON | 27.03–27.29 | 15,818–38,023 | 4,083–8,115 | 60.19–61.02 |

Full Tocolo spent 3.62–3.85 CPU seconds for each elapsed second on
search, versus about one for Light. This helps explain why the energy
ratio is larger than the time ratio. Tokenizers used 16.5–45.6 mJ
per search request. The batched length rule was cheaper than all
of these at **2.47–3.57 nJ** per call, with an empty-command floor
of 0.21–0.28 nJ in that same batching scheme. Earlier single-pass
measurements could not separate the length check from this floor.

[First-pass results](../lab/agent/results/request/request_first.csv) ·
[Request sizes](../lab/agent/results/request/inputs.csv) ·
[Accuracy and individual misses](../lab/agent/results/request/accuracy.csv)

### What if the caller only has one request?

**Give each text its own timer.** We measured the same requests four
times under each condition, changing which method ran first. We took
the median of the four times for each request, then the median across
the 32 requests in its panel. These ranges span the four profiles.
The last two columns include 32 MiB of unrelated memory reads before
every count. Those reads were outside the timer.

| Workload | Light, no extra reads | Light after other reads | Full Tocolo after other reads |
|---|---:|---:|---:|
| Coding JSON | 1.66–1.97 µs | 2.25–2.42 µs | 179–201 µs |
| Search with literal results | 11.52–12.86 µs | 18.49–19.16 µs | 813–1,740 µs |
| Search JSON | 9.98–13.42 µs | 12.29–17.70 µs | 934–2,040 µs |

With or without those extra reads, Light was at least 10× faster
than regular Tocolo on **all 384 paired medians**. Light also beat the default sampler
every time. The speed ratio relative to sampled Tocolo reached 10×
in 379 of 384 comparisons without the extra reads and 378 with them.
The 95th percentile for Light after other reads was 5.10–6.60 µs on
coding and 20.31–25.52 µs across both search panels. This is a
percentile across 32 request medians per profile. It gives only a
rough picture of slow calls.

**Which claims survive tighter load checks?** In the first-pass trials
we kept 144 rotations and discarded 114 attempts. Of those discards,
78 appear in the summary and 36 occurred at the end of interrupted
runs. We kept 48 more rotations for individually timed calls and
discarded 10. No competing build or test was observed during or
in the 30 seconds before any retained rotation. Measured background
load never exceeded 18%. A 10% ceiling and a minimum of three
qualifying first-pass rotations left all four coding comparisons
at 68–77× speed over regular Tocolo and one search comparison at 145×.
Seven search comparisons lacked enough qualifying trials at that
stricter ceiling. No measurements here establish latency on another
CPU or in a language binding.

[Per-request timing](../lab/agent/results/request/request_isolated.csv) ·
[Paired wins](../lab/agent/results/request/wins.csv) ·
[Host checks](../lab/agent/results/request/guard.csv) ·
[Stricter load check](../lab/agent/results/request/sensitivity.csv) ·
[Reproduction](../lab/agent/README.md#verify-the-final-request-comparison)

## How to compare the timings

[Matched costs and errors](../lab/agent/results/matched.csv) joins
the first traversal of each input to the accuracy of that exact
subset. For a fresh request compare `ns` with a full count. For an
update compare it with an exact stream. Divide the exact time by
Light's time to get `speed`. A value of 20 means an average of
20 estimates in the time for one exact count on this workload.
The `passes` flag requires 10× speed and no more than 5% WAPE.
Some studies had other requirements too. Each row describes one
combination of profile, workload and method.

* `ns` and `energy_nj` cover a complete turn even in the fragmented
  test. `ns_per_write` is the cost of one piece. Error on a turn
  compares the change in total counts at successive turn boundaries.
* `from_scratch_speed` includes processing the initial history. It
  charges an exact starting count to any method requiring one. It
  still excludes counter construction. The timed loops use borrowed
  UTF-8 data and already constructed counters.
* Energy is a macOS process estimate across all worker threads. It
  includes the small cost of the measurement exchange. `noop_nj`
  measures that floor separately. Results near it cannot resolve the
  cost of the estimator alone. The conditional [budget comparison](../lab/agent/results/decisions/times.csv)
  includes fallback work and has its own separate decision labels.

We kept **770 rotations** across the counting and budget studies.
The [observer](../lab/climb/quiet.py) saw no compiler or competing
Tocolo build or test during these rotations or in the preceding
30 seconds. Peak load across the last three seconds before each test
was at most 14.96%. During the tests the highest measured background
load was 17.91%, after accounting for observed worker CPU time. The
largest gap between readings was 0.325 seconds. Short activity
between readings can escape detection.

We discarded **133 attempts**. The per-stage summaries record 113
attributed to subsequent successful rotations. The launch logs
record 20 more before interruptions, two on the first panel, twelve
on the 32-turn panel and six on the decision test. We kept the same
cutoffs after every restart. For `quiet_speed` we also require at
least three rotations at or below 10% background load throughout.
[Development jobs](../lab/agent/README.md#how-much-cpu-does-development-use)
could use all 18 logical CPUs and ran separately. The measured
implementations had access to a four-thread pool. Light's scoring
loop does its work on the caller's thread.

[Full reproduction procedure](../lab/agent/README.md) ·
[Portable checks](../lab/agent/audit.py)
