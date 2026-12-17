# How far can one lookup go?

**A single table lookup per three bytes took 54 ns and used 0.408 joules
per million calls.** Its weighted error was 4.12% on 26,144 new inputs
for GPT-4o. A second design using more context got down to **2.99%** at
118 ns. Both cleared the goal of 10× the speed of regular Tocolo with
less than 5% weighted error on this set.

Use [Fast or Balanced](v2.md#choose-a-mode) in the current Rust API. The
choices below are experiments. For a single active family, the **three-byte
stride** is the low-cost candidate and **Corrected** is the accuracy
candidate. **Direct** is worth keeping in the lab as a middle ground.
The answer [changes when switching families](#switching-among-19-families).

## All three GPT-4o mixtures

Across **100,270 texts**, Direct took about half the time of Balanced and
used **47% less CPU energy**. Its weighted error was 0.04 percentage
points higher. Corrected improved on Balanced in all three measures.
The three-byte stride was faster and used less energy than Fast, though
it had 0.12 percentage points more error overall.

| Method | Time per input | CPU J per million calls | Weighted error | Within 5% |
| --- | ---: | ---: | ---: | ---: |
| Known UTF-8 byte length / 4 | ~0.7 ns | 0.0048 | 30.68% | 10.0% |
| Unicode scalar count / 4 | 22.0 ns | 0.159 | 29.01% | 9.5% |
| Three-byte stride | 47.1 ns | 0.355 | 4.18% | 63.8% |
| **Direct** | **59.5 ns** | **0.454** | **3.69%** | **71.0%** |
| V2 Fast | 66.4 ns | 0.484 | 4.07% | 65.4% |
| Balanced through 512 bytes, then Fast | 89.4 ns | 0.683 | 3.81% | 71.9% |
| **Corrected** | **100.0 ns** | **0.753** | **3.21%** | **79.4%** |
| V2 Balanced | 115.8 ns | 0.864 | 3.65% | 73.8% |
| Regular Tocolo | 2,522 ns | 15.94 | 0% | 100% |
| Tocolo sampled | 2,543 ns | 16.11 | 0% | 100% |
| TokenX in Node | 8,793 ns | 66.04 | 9.63% | 34.3% |

This combines the three mixtures below as validation. We pooled the
individual absolute misses over 9,943,870 reference tokens. The last
column counts the share of 56,373 inputs with 20 or more tokens that
landed within 5% of their true count. Time and energy weight each
mixture's measured costs by the number of calls. The 512-token blocks
and constructed long contexts are separate tests.

Direct and Corrected were 42.4× and 25.2× faster than regular Tocolo.
Against the Unicode rule they took 2.7× and 4.5× as long. A 512-byte
switch still had a slightly higher hit rate than Direct, but added
about 50% more time and energy. It can be useful with the existing
library while we evaluate the new scorers.

**How much depends on the mix?** Corrected improved on Balanced in
all 13 GPT-4o input groups. Removing any one group left a gain of 0.34
to 0.48 percentage points. Direct beat Fast in 10 groups and Balanced
in eight. Against Balanced, omitting one group could change Direct's
result from 0.06 points better to 0.12 points worse. Treat those two
as close on aggregate error. This sensitivity check measures changes
in the input mix. It does not give statistical confidence intervals.

## Try the local comparison

With the [lab tables and local reference](../lab/README.md#one-lookup-per-three-bytes)
staged, run this from the root of Tocolo Light.

```sh
printf '%s' 'How many tokens are in this sentence?' | python3 lab/boundary_count.py --reference
python3 lab/boundary_count.py --family cl100k --reference --json < input.txt
```

The command uses the Rust scorers and a standard-library Python launcher.
It reads one UTF-8 text, including any trailing newline. The input stays
in memory. Omit `--reference` to skip the exact tokenization. This command
includes startup, building the worker if needed and reading the tables.
The timings below isolate the counting loop after setup.

## The newest 26,144 inputs

Each row processes the same 3,000,736 GPT-4o reference tokens. Lower
time, energy and error are better. **Within 5%** counts how often an
individual estimate was within 5% of the reference, among 16,828 texts
of at least 20 tokens. Higher is better in that column. **Weighted error**
is total absolute token misses divided by the reference token total,
including the shortest inputs. Overcounts and undercounts never cancel.

| Method | Time per input | CPU J per million calls | Weighted error | Within 5% |
| --- | ---: | ---: | ---: | ---: |
| Known UTF-8 byte length / 4 | ~0.7 ns | 0.0047 | 31.44% | 11.9% |
| Unicode scalar count / 4 | 23.3 ns | 0.169 | 28.92% | 11.3% |
| Three-byte stride, 1.5 KiB | 51.1 ns | 0.378 | 4.26% | 64.5% |
| **Three-byte stride, 3 KiB** | **54.3 ns** | **0.408** | **4.12%** | **64.9%** |
| Direct | 70.0 ns | 0.533 | 3.55% | 72.6% |
| V2 Fast | 76.5 ns | 0.559 | 4.37% | 56.2% |
| Balanced through 512 bytes, then Fast | 102.9 ns | 0.788 | 3.99% | 66.0% |
| **Corrected** | **117.6 ns** | **0.883** | **2.99%** | **81.4%** |
| V2 Balanced | 136.9 ns | 1.021 | 3.47% | 70.3% |
| Regular Tocolo | 3,335 ns | 20.87 | 0% | 100% |
| Tocolo sampled | 3,354 ns | 21.01 | 0% | 100% |
| TokenX 2.2.1 in Node | 10,372 ns | 77.62 | 9.90% | 37.1% |

- The three-byte stride took **2.33×** the time and **2.42×** the CPU
  energy of counting Unicode scalars. Against regular Tocolo it was
  **61.4× faster** and used **1/51** of the CPU energy. Knowing the
  UTF-8 byte length lets the division rule run near the empty-loop cost.
- Corrected was **28.3× faster** than regular Tocolo at **1/23.6** of
  the energy. It used 13.4% less CPU energy than v2 Balanced. On the
  same inputs its error on short texts averaged 0.71 tokens. Among texts
  with at least 20 tokens, 1.69% were undercounted by more than 10%
  and the 99th percentile absolute percentage error was 13.64%.
- Direct used about half the CPU energy of Balanced with slightly higher
  weighted error. The [512-byte switch](energy.md#is-512-bytes-a-middle-ground)
  needs only the existing public API. Direct beat the switch here in
  time, CPU energy, weighted error and share within 5%.
- Regular and default sampled Tocolo both gave the exact count for every
  input here. CPU time and energy were close. TokenX starts with existing
  JavaScript strings. The Rust methods start with borrowed UTF-8. Loading,
  copying across languages and API-specific message framing are excluded.

## How the three designs work

The [boundary study](boundaries.md#what-changed) learned where tokens
start in 520,547 calibration texts, then reduced the accumulated error
against whole-text totals. A table stores the learned costs. The runtime
sums integers and never constructs a token or searches a vocabulary.

| Lab key | Steps through the input | Work at each step | Interior sample limit |
| --- | --- | --- | --- |
| `stride3` | 3 bytes | One read for three disjoint bytes | 3 KiB |
| `direct_auto` | 2 bytes | One read for two bytes and their left neighbor | 4, 8 or 16 KiB |
| `corrected_auto` | 2 bytes | Direct plus a correction from four neighboring bytes | 4, 8 or 16 KiB |

For a block `abc` the stride-three design estimates how often `a` begins a
token and how often `a|b` and `b|c` are token boundaries. It learns a
residual for the triple as a whole. All four terms fit in one precomputed
byte indexed by the three bytes. It trades the preceding context of `a` for
fewer lookups. The cost unit is 1/64 of a token. Values have a bias of 64
and saturate at the byte limits. We reserve 40 of those units for the
certain start of the text and learn the remainder. This fixed offset was a
design choice. A single final rounding step converts the sum to tokens.

The first and last blocks are always included. Only sampled interior
blocks are extrapolated. The 3 KiB budget uses 128 windows of 24 bytes.
The 1.5 KiB version uses 64. The special repeated non-ASCII input detector
keeps the existing 2 KiB cap. A block can cross a UTF-8 character boundary.
The loop uses safe Rust, one thread, integer arithmetic and eight unrolled
loads at a time. The direct tables use 16 MiB per family, and Corrected
adds 1 MiB. This study also explored carrying extra bits from a neighboring
byte and packing four bytes into one index. Neither consistently improved
the validation tradeoff, so the final test used the simpler rules.

## What changes across texts and families?

For GPT-4o the ordering held across all three test mixtures for Corrected
versus Balanced. The three-byte stride was consistently cheaper than Fast.
Its accuracy relative to Fast depended on the content.

| Raw GPT-4o inputs | Three-byte stride | Fast | Direct | Corrected | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| 38,633 earlier validation texts | 4.22% | 4.19% | 3.74% | 3.24% | 3.67% |
| 35,493 boundary-study texts | 4.20% | 3.75% | 3.74% | 3.36% | 3.76% |
| 26,144 new texts | 4.12% | 4.37% | 3.55% | 2.99% | 3.47% |
| 4,966 English blocks of ~512 tokens | 2.38% | 2.02% | 1.87% | 1.46% | 1.51% |
| 40 constructed mixed contexts of ~128k tokens | 2.53% | 3.24% | 1.34% | 1.34% | 1.19% |

At 128k tokens the three-byte scorer took 0.45 µs per input and
Corrected 6.52 µs. Balanced took 7.77 µs and had the lowest error of
the three. The 40 contexts are 20 pairs of layouts that reuse the same
text. The older [energy experiment](energy.md) also compares regular and
sampled Tocolo with parallelism turned on and off.

On the new inputs, 4,982 serialized conversations made a difference.
The three-byte stride reduced GPT-4o error there from 6.19% with Fast
to 3.79%. For unwrapped replies Fast scored 3.75% and the three-byte
stride 4.61%. Corrected improved on Balanced in each of ten input
categories. Its error still reached 7.42% on short multilingual questions.
Its biggest absolute miss on the new set was 220 tokens. Use an exact
count to enforce a hard limit.

Across the **19 exact local reference families**, the same new texts
contain 64,932,007 reference tokens. Corrected reduced pooled error from
**2.99% to 2.42%** versus Balanced and won in all 19. The three-byte stride
beat Fast in 16 families. Direct beat Fast in all 19. The seven additional
families without exact local reference counts are excluded.

| Weighted error over 19 families | Three-byte stride | Fast | Direct | Corrected | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt, reply and serialized exchange | 4.25% | 5.15% | 3.73% | 2.76% | 3.57% |
| Questions and passages in seven languages | 3.53% | 3.32% | 3.03% | 2.67% | 2.76% |
| Python and Rust | 2.25% | 2.68% | 1.97% | 1.78% | 2.06% |
| CSV and JSON | 3.52% | 3.22% | 2.46% | 2.07% | 3.23% |
| All inputs | 3.54% | 3.65% | 2.91% | 2.42% | 2.99% |

## Switching among 19 families

**Direct** was faster than Balanced and used about half as much CPU
energy when the family changed on every request. Its error was slightly
lower, too. **Corrected** had the lowest error but lost its single-family
speed advantage. Treat active family count as a deployment choice.

We shuffled the new inputs and assigned one family to each text in
rotation, 1,376 texts per family. We then grouped requests by family
without changing their order within each group. Every estimate matched
after reversing the permutation. The same 26,144 texts count once here,
compared with 19 times in the pooled result above.

| Method | Grouped ns | Rotating ns | Grouped CPU µJ | Rotating CPU µJ | Weighted error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three-byte stride | 70.3 | 97.8 | 0.515 | 0.660 | 3.54% |
| Fast | 81.1 | 126.3 | 0.649 | 0.991 | 3.60% |
| Direct | 89.0 | 131.2 | 0.659 | 0.860 | 2.87% |
| Balanced | 141.6 | 214.2 | 1.136 | 1.729 | 2.99% |
| Pair lookups with correction | 141.6 | 282.0 | 1.103 | 1.577 | 2.59% |
| Corrected | 174.4 | 287.2 | 1.184 | 1.645 | 2.38% |

As a control we processed both text orders using only the GPT-4o
Corrected table. Changing the text order alone moved the time from
129.7 to 130.5 ns and the energy from 1.060 to 1.068 µJ. The large
slowdown with 19 tables is consistent with reduced cache locality.
We did not measure cache misses directly. About 1 GiB of lab tables
was resident for the comparison of all six methods.

Five processes per order each ran five randomized rounds. The fastest
and slowest rotating process medians were 283 and 296 ns for Corrected
and 211 and 215 ns for Balanced. In an earlier build with an unused
reference dependency, timing varied much more between processes.
Corrected was slower than Balanced in every rotating trial of both
builds. Small energy differences varied between runs.

## Can tokenizers share a correction?

**Yes, if we refit each family's base table.** The four-byte corrections
for the 19 tokenizers often look alike. We averaged each signed byte
across the families, rounded once, then kept that common table fixed.
The new fit subtracts its contribution from the local boundary estimates
and from whole-text totals before learning the family-specific rates.
This uses the same 520,547 calibration inputs as before.

To separate the benefit of memory reuse from accuracy changes, we ran
the same scorer with either one common table or 19 identical copies.
The estimates matched on every input. With the family changing on every
call, **sharing saved 28% in time and 19% in CPU energy**. With only one
family loaded the difference was below 1% on both measures.

| Rotating 19 families | Time | CPU µJ | Weighted error | Within 5%¹ |
| --- | ---: | ---: | ---: | ---: |
| Fast | 127 ns | 0.936 | 3.60% | 61.4% |
| Direct | 131 ns | 0.861 | 2.87% | 75.2% |
| Averaged corrections, original rates | 201 ns | 1.319 | 3.52% | 74.4% |
| **Shared corrections, refit rates** | **205 ns** | **1.335** | **2.46%** | **81.5%** |
| Separate 64 KiB corrections | 206 ns | 1.362 | 2.61% | 79.1% |
| Balanced | 219 ns | 1.645 | 2.99% | 74.3% |
| Separate 256 KiB corrections | 230 ns | 1.461 | 2.47% | 80.7% |
| Identical copies, refit rates | 284 ns | 1.648 | 2.46% | 81.5% |
| Corrected, separate 1 MiB corrections | 291 ns | 1.654 | 2.38% | 82.7% |

¹ Of requests with 20 or more reference tokens. Each text was assigned
to one family, keeping the same assignments as in the preceding test.

- With requests **grouped by family**, the common table took 154 ns and
  1.083 µJ. Balanced took 145 ns and 1.097 µJ. Independent 64 KiB tables
  were a good compromise at 130 ns and 0.870 µJ with 2.61% error.
- With **only GPT-4o** on the shuffled inputs, sharing bought little.
  Independent 64 KiB tables took 107 ns and 0.807 µJ with 3.24% error.
  The original Corrected scorer took 133 ns and 1.010 µJ with 2.99% error.
  Each comparison here includes the same request routing code.
- Replaying **every text on every family** in the 26,144-input set,
  simply averaging the corrections gave Mistral Legacy 10.82% error.
  After refitting that fell to 2.07%. Pooled over all 19 families,
  sharing beat Balanced in all three validation mixtures. On the newest
  mixture it improved on Balanced in every family, though the multilingual
  subset still favored Balanced, 2.76% versus 2.80%.

| Pooled error, 19 families | Balanced | Direct | Shared, refit | Corrected |
| --- | ---: | ---: | ---: | ---: |
| 38,633 inputs | 3.34% | 3.42% | 2.92% | 2.87% |
| 35,493 inputs | 3.68% | 3.63% | 3.32% | 3.33% |
| 26,144 inputs | 2.99% | 2.91% | 2.49% | 2.42% |

This was a separate validation run. Each of three orders used five
fresh processes and five randomized rounds per process. The shortest
batch took 66.47 ms. The 15 idle controls read zero. We replayed the
requests one family at a time and checked every routed prediction. These
results measure warm counting with preselected profiles. They exclude
the cost of loading the tables or looking up model names.

[Shared correction data](shared.json) ·
[Reproduction instructions](../lab/README.md#shared-correction-experiment)

## Measurement and limits

- The new inputs include 14,752 prompts, replies and serialized exchanges
  from Alpaca, 8,929 MLQA questions and passages, 568 fragments from six
  Python and Rust projects and 1,895 CSV and JSON inputs from nine Vega
  files. We excluded earlier selections. The calibration inputs and
  objective stayed separate from these tests. Once inspected, these
  examples are validation data for any further changes.
- For GPT-4o and GPT-4 we independently verified all 52,288 local reference
  counts with tiktoken. On GPT-4 the three-byte stride had 3.09% error,
  Direct 2.60% and Corrected 1.99%. Other profiles use the pinned local
  Tocolo 2.1.0 references. These measurements cover raw text only.
- On an Apple M5 Max running macOS 27.2.1, Light used one caller thread.
  Rust 1.100.1 used release optimization and thin LTO. Tocolo enabled
  SIMD and parallelism. Node 22.17.0 ran TokenX 2.2.1. We used seven
  processes per runtime for the new GPT-4o set and three on each of the
  five other workloads, for 44 processes. Within each process, five
  randomized rounds targeted 100 ms per batch. Figures are medians of
  process medians. The shortest batch took 79.77 ms in that comparison
  and 76.37 ms in the family order test. All 54 idle controls read zero.
- Following the [energy protocol](energy.md#measurement-and-limitations),
  an independent process reads macOS estimates of CPU energy across all
  threads. One microjoule per call equals one joule per million calls.
  This excludes memory-system and other device energy. These warm runs
  cannot predict startup time, battery drain or results on other CPUs.

[Results and error breakdowns](stride.json) ·
[Switching costs](family-order.json) ·
[Reproduction instructions](../lab/README.md#one-lookup-per-three-bytes)
