# Speed, CPU energy and error

**Fast and Balanced are the two starting points.** Use Fast for frequent
updates and Balanced when a better count justifies the extra work. In this
GPT-4o test, moving from Fast to Balanced spent **0.305 extra joules per
million calls** and cut weighted error by **0.52 percentage points**.
The share of inputs within 5% rose from 68.2% to 75.9% among inputs with
at least 20 tokens.

These are warm, local counts on one Apple M5 Max. Energy is the CPU
energy attributed to the counting process by macOS. It excludes the
rest of the machine and any cost of running an LLM.
The [boundary experiments](boundaries.md) use this same measurement
method to compare new scorers with the two recommended modes.

## What a million calls cost

Each row processes the same 38,633 texts. These include prompts, replies,
multilingual Q&A, source, tools, JSON and CSV. Together they contain
2,843,908 reference tokens. Smaller numbers are better in each column.
One joule per million calls is one microjoule per call.

| Method | Time per call | CPU joules per million calls | Weighted error |
| --- | ---: | ---: | ---: |
| Known UTF-8 length / 4 | 0.70 ns | 0.0047 | 28.86% |
| Unicode scalar count / 4 | 22.1 ns | 0.134 | 27.60% |
| Light v2 Tiny | 53.6 ns | 0.364 | 5.26% |
| **Light v2 Fast** | **58.8 ns** | **0.407** | **4.19%** |
| **Light v2 Balanced** | **100.1 ns** | **0.711** | **3.67%** |
| Light v2 Full | 105.1 ns | 0.742 | 3.61% |
| Light v1 Balanced | 165.8 ns | 0.981 | 5.79% |
| Tocolo sampled | 2,127 ns | 11.55 | 0% |
| Regular Tocolo | 2,214 ns | 11.60 | 0% |
| TokenX 2.2.1 in Node | 7,277 ns | 52.31 | 10.25% |

Fast was 37.7× faster than regular Tocolo and used 1/28.5 of its CPU
energy. Balanced was 22.1× faster and used 1/16.3 of its CPU energy.
Fast used 3.0× the energy of counting Unicode scalars, Balanced 5.3×.
With a known byte length, the division rule is almost free. The empty
Rust loop with dispatch alone cost 0.69 ns and 0.0044 J per million
calls. We subtract no overhead. Ratios against that floor have little
precision. Both length rules round up.

Default sampled Tocolo fell back to exact counting on all these texts.
Small timing differences between the two Tocolo rows vary between runs.
TokenX starts with existing JavaScript strings and includes the Node
runtime. The Rust measurements start with existing `&str` values. No row
includes a language bridge, tokenizing an API message wrapper or loading inputs.

## Is 512 bytes a middle ground?

There are two knobs. The **stride** selects which byte positions contribute
a score. The **budget** limits how many bytes the windows cover. Fast uses
every second position up to 2 KiB. Balanced uses every position up to
4 KiB, raising its limit to 8 or 16 KiB for long texts. Tiny already uses
the Fast scorer with a 512-byte budget.

| Experiment on the same texts | ns/call | J/million calls | Weighted error | Within 5%¹ |
| --- | ---: | ---: | ---: | ---: |
| Fast with a 4 KiB cap | 60.8 | 0.419 | 4.16% | 68.3% |
| Balanced through 256 B, then Fast | 76.8 | 0.538 | 3.98% | 72.6% |
| Dense scoring capped at 512 B | 82.1 | 0.580 | 4.80% | 72.1% |
| Balanced through 512 B, then Fast | 84.1 | 0.595 | 3.92% | 74.2% |
| Balanced through 512 B, then wider Fast² | 86.4 | 0.606 | 3.88% | 74.3% |
| Dense scoring capped at 1 KiB | 90.6 | 0.633 | 4.12% | 74.9% |
| Dense scoring capped at 2 KiB | 96.8 | 0.687 | 3.75% | 75.8% |

¹ Of 20,178 texts with at least 20 reference tokens.
² Fast with a 4 KiB cap, raised to 8 KiB for inputs of 32 KiB or more.

A fixed 512 B cap drops too much of longer inputs. As a **switch point**,
512 B works better. Both switch policies use two sets of rates,
which increases the amount of table data accessed. Try the simpler
switch with two counters resolved once, using the existing API.

```rust
use tocolo_light::v2::{Estimator, Mode};
let balanced = Estimator::new("gpt-4o").unwrap();
let fast = balanced.with_mode(Mode::Fast);
let count = |text: &str| {
    let counter = if text.len() <= 512 { balanced } else { fast };
    counter.tokens(text)
};
assert_eq!(count("hello world"), 2);
```

These are lab policies. The four v2 modes and their results are unchanged.

## What changes with input length?

Energy below is in **microjoules per text**. Each cell gives energy
followed by weighted error. The 512-token inputs are English blocks
averaging 2,372 **bytes**. At that size a sequential pass with the 4 KiB
cap frequently avoids setting up windows, saving both time and energy.
The three longer workloads mix English, multilingual and source text in
grouped and interleaved arrangements. The largest one has 20 pairs of
arrangements. It is too small to rank nearby policies reliably.

| Target tokens | Texts | Fast | Fast with 4 KiB cap | 512 B switch to wider Fast | Balanced |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 4,966 | 3.34 / 2.02% | 2.80 / 1.86% | 2.81 / 1.86% | 5.13 / 1.51% |
| 8,192 | 660 | 4.39 / 3.29% | 8.87 / 2.37% | 14.26 / 1.76% | 24.28 / 1.47% |
| 32,000 | 168 | 3.96 / 3.53% | 8.17 / 2.60% | 16.79 / 1.85% | 55.32 / 1.28% |
| 128,000 | 40 | 3.97 / 3.24% | 7.73 / 2.03% | 15.56 / 2.18% | 53.94 / 1.19% |

The simple 512 B switch uses Fast for every text in this table. A larger
sample changes which regions are read. It can miss some regions the
smaller sample saw.

## How much does parallelism cost?

All rows here process the same 40 texts averaging about 128k tokens each.
The cores column is aggregate CPU time divided by elapsed time. It measures
average occupancy during the batch. Fractional values are expected.

| Method | Time per call | Average cores | CPU energy per call | Weighted error |
| --- | ---: | ---: | ---: | ---: |
| Light v2 Fast | 0.56 µs | 1.00 | 3.97 µJ | 3.24% |
| Light v2 Balanced | 8.29 µs | 1.00 | 53.94 µJ | 1.19% |
| Light v2 Full | 164 µs | 1.00 | 1,243 µJ | 0.64% |
| Tocolo sampled, parallel | 464 µs | 11.37 | 11,334 µJ | 0.74% |
| Tocolo sampled, serial | 1,252 µs | 0.99 | 6,164 µJ | 0.74% |
| Regular Tocolo, parallel | 724 µs | 10.11 | 23,780 µJ | 0% |
| Regular Tocolo, serial | 4,948 µs | 1.00 | 23,908 µJ | 0% |
| TokenX in Node | 15,837 µs | 1.07 | 113,656 µJ | 5.61% |

Parallel sampled Tocolo was 2.70× faster at 1.84× the energy of the
serial build. Parallel regular Tocolo was 6.83× faster with similar energy.
The two regular energy ranges overlap. At 32k tokens parallel regular
Tocolo used 8.06 mJ versus 6.07 mJ serial. Multiplying elapsed time by a
single assumed wattage would hide these differences.

## Measurement and limitations

- The same GPT-4o labels and public Light outputs as the [v2 comparison](v2.md)
  were verified again. Weighted absolute percentage error is the sum of
  absolute token misses divided by total reference tokens. Variants explored
  here use these sets for validation. No evaluation text or label was fitted.
- The metered run makes one pass over the five sets in sequence, repeating
  whole passes. The earlier time report combined five individual medians.
  Small changes in elapsed time are expected. Long texts are constructed
  from the older validation data. Input layouts within a pair are correlated.
- Each runtime and workload starts three processes in succession. Each
  process runs five shuffled rounds, targeting at least 100 ms per batch
  using a previous timing. The smallest actual batch was 34.76 ms. Results
  are medians of process medians. All 45 idle checks over 50 ms had zero
  reported energy change. Fast ranged from 0.407 to 0.410 µJ per text and
  Balanced from 0.709 to 0.712 µJ on the five-set mix.
- A separate observer samples `proc_pid_rusage` before and after a batch.
  It differences `ri_energy_nj` and converts user plus system ticks to
  nanoseconds using the system timebase. Apple's [Recount documentation](https://github.com/apple-oss-distributions/xnu/blob/main/doc/observability/recount.md)
  describes CPU accounting at context switches. The observer waits 5 ms
  on either side to let the counting threads block. The task totals include
  worker threads and a small command and reply cost. The timer inside the
  worker excludes these waits, commands and replies. CPU energy is an OS
  estimate. It cannot establish battery drain, wall power or memory-system
  energy, or predict results on another processor.
- Host macOS 27.2.1 arm64, Rust 1.100.1 release with thin LTO, Node 22.17.0.
  Both Tocolo 2.1.0 builds enable SIMD. Only the parallel build enables
  its parallel feature. Light uses one caller thread. All scoring tables,
  caches and inputs are already resident during timing.

[Aggregate data including process medians, per-input-set error, cycles,
instructions and joules per million input tokens](energy.json) ·
[Reproduction instructions](../lab/README.md#cpu-energy-and-sample-budgets)
