# Counting a growing agent request

**Keep a running count when the history is unchanged.** Subtracting
two independently sampled totals is unreliable. On the first set of
128 coding issues, Pair128 measured each complete request with 2.69%
weighted error. Subtracting successive estimates gave **65.16% error
on the tokens added at each turn**. A rolling version of the same
scorer reduced update error to **2.89%**. The distinction matters when
deciding how much of a tool response to keep.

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
