# Learning from token boundaries

**One prototype improved accuracy, time and CPU energy together.** On
35,493 new texts for GPT-4o, the corrected three-byte scorer cut error
from 3.76% to **3.40%**, took **14% less time** and used **14% less
CPU energy** than v2 Balanced. It ran on one thread. Relative to regular
Tocolo it was **25.7× faster** and used **1/21.3 of the CPU energy**.

Keep [Fast and Balanced](v2.md#choose-a-mode) as the two recommended
choices. These experiments live in the [Rust lab](../lab/README.md#token-boundary-experiments).
They leave the Rust library, CLI, C ABI and language bindings unchanged.
The new tables are generated locally.
The [next study](stride.md) tests these choices and one lookup per
three bytes on 26,144 additional inputs.

## How to read the results

Each row counts the same raw strings. The first three numbers should be
small. The right column should be large. **Weighted error** is total
absolute token misses divided by total reference tokens. The **within 5%**
column is the percentage of individual texts within 5% of their true count,
among the 19,367 texts with at least 20 tokens. One microjoule per input
equals one joule per million calls.

| GPT-4o, 4,099,226 reference tokens | Time per call | CPU J per million calls | Weighted error | Within 5% |
| --- | ---: | ---: | ---: | ---: |
| Direct three-byte lookup | 62.7 ns | 0.469 | 3.80% | 69.4% |
| Current Fast | 69.9 ns | 0.507 | 3.75% | 70.4% |
| Pair lookups with correction | 105.4 ns | 0.800 | 3.61% | 76.4% |
| **Corrected three-byte lookup** | **105.5 ns** | **0.781** | **3.40%** | **77.8%** |
| Current Balanced | 122.9 ns | 0.907 | 3.76% | 74.7% |
| Check every gap and verify context | 231.1 ns | 1.578 | 3.26% | 80.5% |
| Regular Tocolo | 2,713.4 ns | 16.668 | 0% | 100% |

The corrected scorer got closer than Balanced on 11,284 inputs, tied
on 14,217 and did worse on 9,992. It saved 14,826 absolute token misses
in total. On inputs with at least 20 tokens, the share undercounted by
more than 10% fell from 3.06% to 1.48%. On shorter inputs, mean absolute
error went from 0.69 to 0.64 tokens. Its worst miss grew from 502 to 556
tokens. Use exact tokenization to enforce hard limits.

## What changed

The [previous revision](v2.md) learned from total counts. Its second fit
adjusted only costs for digits, punctuation, tabs and line endings. This
time we also asked **where each token starts**, including splits inside
a UTF-8 character. The same 520,547 calibration texts give many millions
of local examples. All the learning happens offline.

1. Count how often each pair of bytes straddles a token boundary.
   For rare pairs, borrow evidence from coarse character classes.
2. Estimate two adjacent token starts at once. In four neighboring bytes
   `a b c d`, these are the gaps `a|b` and `b|c`. Adjust the sum for the
   specific triple `a b c`, then optionally for the full four-byte context.
3. Fit the remaining errors against whole-text totals with regularized
   least squares. This compensates for small biases that add up over a
   document. Quantize once and discard the training machinery.
4. At inference, advance two bytes at a time. Precomputing the two pair
   rates and triple adjustment for each possible triple makes the direct
   scorer (`direct8`) **one indexed byte load per two input bytes**. The
   corrected scorer (`corrected8`) adds a signed byte from a hashed table
   indexed by all four bytes. The 8 denotes the stored bit width.

The two tables take 16 and 17 MiB per family respectively. Keeping the
two pair lookups separate (`paired`) cuts this to 1.125 MiB and was
competitive when switching families. The slower `tagged` scorer examines
every gap and checks that a context matches the most frequent word in its
hash bucket before applying a correction. It was the most accurate of these
on both new GPT tests. Doubling the per-entry precision of the three-byte
lookup (`corrected`) bought just 0.008 percentage points on GPT-4o.

The Rust loop uses little-endian loads, integer sums, eight independent
lookups per unrolled iteration and no heap allocation. It preserves both
ends of the input and uses real neighboring bytes at sampled positions.
The existing special cases for repeated inputs still apply.

## How well it transfers

The same design was fit separately to 19 locally exact reference
tokenizers. The seven profiles with estimated reference counts are
excluded. The GPT-4o and GPT-4 results also have independent tiktoken
checks. Each number below is weighted error. Across families, the total
denominator is 88,720,473 tokens on the same 35,493 strings.

| Reference or source | Fast | Balanced | Direct | Pairs with correction | Corrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-4o | 3.75% | 3.76% | 3.80% | 3.61% | 3.40% |
| GPT-4 | 3.50% | 3.28% | 3.44% | 3.26% | 3.10% |
| Mistral Legacy | 3.23% | 3.38% | 3.69% | 2.70% | 3.57% |
| All 19 | 3.61% | 3.68% | 3.67% | 3.49% | **3.36%** |
| English prompts and replies, all 19 | 4.30% | 3.43% | 4.33% | 3.34% | 3.27% |
| Multilingual Q&A, all 19 | 3.34% | 2.83% | 3.07% | 2.94% | 2.75% |
| Rust, all 19 | 3.52% | 2.93% | 2.71% | 3.67% | 3.26% |
| CSV and JSON, all 19 | 3.48% | 4.68% | 4.21% | 3.77% | 3.79% |

Corrected beat both Fast and Balanced for 18 of 19 families. Mistral
Legacy exposed no usable spans, so its fit used totals alone. Four
other profiles lacked usable spans on 1,113 of 520,547 calibration
texts. Those texts contributed to the total-count fit only. All other
calibration spans partitioned the original bytes and matched the
reference token counts.

**The input mix matters.** On GPT-4o, Corrected improved compact JSON
from 6.48% to 3.30% and indented JSON from 4.39% to 1.69% versus Balanced.
Fast still won on CSV, which contributed 31% of all reference tokens.
Short multilingual questions had 7.33% error even with Corrected. On
GPT-4 Rust code, error rose from 3.03% to 3.80%. On the earlier 38,633
texts, now validation, Corrected improved on Balanced across all 19
profiles, from 3.34% to 2.85% pooled.

## Controls and interpretation

- The new test contains 23,430 English prompts and responses, 7,685
  multilingual questions and passages, 1,187 Rust fragments from five
  crates and 3,191 CSV and JSON samples from ten files. The inputs were
  selected independently of predictions. We froze the two GPT scorers
  before inspecting results. Subsequent sampling comparisons and any
  future revisions treat these inputs as validation. In particular, we
  did not fit to any of the 35,493 inputs or their labels.
- The second GPT tokenizer, GPT-4, gave 3.10% error at 103.6 ns and
  0.778 µJ for Corrected, versus 3.28% at 123.1 ns and 0.907 µJ for
  Balanced. Corrected improved over Balanced when omitting each source
  in turn on GPT-4o. On GPT-4 the gain disappeared if we left out
  CSV and JSON. Timings cover these two families only.
- On shuffled validation inputs alternating GPT-4o and GPT-4, Corrected
  took 111.3 ns and 0.796 µJ versus 115.1 ns and 0.874 µJ for Balanced.
  The smaller pair-based model took 101.0 ns and 0.736 µJ. We checked
  that shuffling inputs and changing family order preserved predictions.
  These are warm measurements. Cold starts and switching among dozens
  of models could change which design wins.
- As in the [CPU energy study](energy.md#measurement-and-limitations), the
  Mac estimates CPU energy for the counting process across all threads.
  This excludes other hardware, loading data, resolving the model and
  language bridges. On the Apple M5 Max we used three processes per
  workload in succession, five randomized rounds per process, and the
  median of their medians. All 33 idle controls for the first experiment
  read zero. Its shortest measured batch was 82.97 ms. The three
  GPT-4o Corrected process medians on the new set ranged from 103.6 to
  105.6 ns and 0.779 to 0.782 µJ.

## Changing the sample budget

We held the direct and corrected tables fixed, varied the number
and placement of scored bytes, and repeated the measurements with
all controls. The original prototypes use 4 KiB in 32-byte windows.
For this experiment we also tried 2 KiB in 16-byte windows, 8 KiB in
32-byte windows and the Balanced budget of 4, 8 or 16 KiB in 64-byte
windows. These capacities refer to interior payload. Endpoints and
neighboring bytes for context are extra.

Here are results for 20 matched pairs of constructed 128k-token GPT-4o
contexts. English, multilingual passages and code appear in sections
or interleaved. Each row uses one caller thread.

| Scorer and sample | Time per input | CPU µJ per input | Weighted error |
| --- | ---: | ---: | ---: |
| Direct, 2 KiB | 0.44 µs | 3.20 | 1.91% |
| Fast | 0.54 µs | 3.98 | 3.24% |
| Corrected, 4 KiB | 1.68 µs | 11.34 | 2.26% |
| Corrected, 8 KiB | 3.32 µs | 22.28 | 1.52% |
| Corrected, Balanced budget | 6.36 µs | 42.34 | 1.34% |
| Balanced | 7.68 µs | 53.78 | 1.19% |

Balanced still wins on accuracy here. At 32k tokens, giving Corrected
the Balanced budget yielded almost the same error as Balanced (1.28%)
at 6.67 µs versus 8.10 µs. These pairs reuse content and are a small
test of how placement affects sampling. More bytes do not guarantee
better coverage of every layout.

The 268 complete technical documents told a different story. The
corrected model with the Balanced budget took 0.91 µs at 1.61% error
versus 1.11 µs at 2.15% for Balanced. The fixed 8 KiB sample reduced
error to 1.20%, costing 1.35 µs and 10.27 µJ. On the earlier English
size tests a fixed 4 KiB became less attractive as length grew. On
the shortest blocks of about eight tokens even that scorer missed by
5.92% overall. On synthetic decimal CSV, Balanced had 0.62% error and
Corrected 1.74%. Check both the input type and the size distribution
before picking a single budget.

## Repeated comparison with the baselines

The second experiment timed each Rust option alongside the baselines
on the same 35,493 GPT-4o texts. TokenX 2.2.1 used the same texts in
a separate Node process. The 512-byte switch is available with the
[two existing counters](energy.md#is-512-bytes-a-middle-ground).

| Method | Time per call | CPU J per million calls | Weighted error |
| --- | ---: | ---: | ---: |
| Known UTF-8 byte length / 4 | ~0.7 ns | 0.0046 | 31.39% |
| Unicode scalar count / 4 | 23.3 ns | 0.160 | 30.05% |
| Direct, Balanced budget | 62.3 ns | 0.475 | 3.74% |
| Fast | 70.7 ns | 0.531 | 3.75% |
| Balanced through 512 bytes, then Fast | 92.4 ns | 0.704 | 3.61% |
| Corrected, 4 KiB | 104.1 ns | 0.790 | 3.40% |
| **Corrected, Balanced budget** | **105.5 ns** | **0.796** | **3.36%** |
| Corrected, 8 KiB | 109.5 ns | 0.830 | 3.35% |
| Balanced | 124.5 ns | 0.917 | 3.76% |
| Tocolo sampled | 2,717 ns | 17.06 | 0% |
| Regular Tocolo | 2,735 ns | 16.79 | 0% |
| TokenX in Node | 9,679 ns | 73.52 | 9.00% |

Corrected with the Balanced budget took 4.5 times as long as counting
Unicode scalars and about 1/26 of the time of regular Tocolo. Its share
within 5% on texts of at least 20 tokens was 77.9%. Both length rules
round up. A known byte length takes near the cost of the empty loop.
Default sampled Tocolo returned the exact count for all these inputs.

Across all 19 exact families the 512-byte switch improved over Fast
on every family in both mixtures. It beat Balanced on 16 of 19 families
on the new texts and just one on the earlier mix. The new texts had
3.49% pooled error with the switch, 3.33% with the adaptive corrected
model and 3.31% with the 8 KiB corrected model. Both corrected variants
beat Fast and Balanced for all families except Mistral Legacy.

We saw more variation between processes on the two short-input
mixtures, so we extended both from three to seven processes per
runtime, retaining all original results and using the identical
native executable. Long workloads retained three. The shortest
batch was 43.23 ms and all 58 idle controls read zero change. On the
new texts the process medians ranged from 100.9 to 119.8 ns for the
adaptive corrected scorer and 119.1 to 124.6 ns for Balanced. The
fixed 4 KiB corrected scorer had a wider range of 99.7 to 159.1 ns.
Treat small differences cautiously. Each table compares results
within a run, and the same workload can vary across runs.

[First experiment and error breakdowns](boundaries.json) ·
[19 profiles and earlier format tests](boundary-profiles.json) ·
[Sampling and baseline comparison](boundary-sampling.json) ·
[Reproduction and local count command](../lab/README.md#token-boundary-experiments)
