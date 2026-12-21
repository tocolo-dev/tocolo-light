# How much code does each estimator need?

**I’d start with one public count operation using Selective.**
For a whole prompt, that meets both targets most often. Keep Fast and
Balanced available internally. Direct has the simplest rule and the lowest
latency, so it has the strongest case for a separate build. The existing
library and preview keep their defaults.

## Counted lines and measured packages

Each standalone library includes one tokenizer family, a safe allocation-free
`no_std` Rust counter, model resolution, estimate metadata, a test, a README,
notices and a lockfile. The packages cover raw text only. They exclude the
training tools, reference tokenizer, media, streaming, bindings and CLI.
These are measured sizes for working packages. There may be room to shrink them.

| `o200k` package | Scorer lines | API lines | Runtime total | Files | Source tree | Cargo download | Runtime tables |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct 4 KiB | 157 | 46 | 203 | 14 | 3.51 MiB | 2.21 MiB | 16.06 MiB |
| Fast | 165 | 47 | 212 | 15 | 4.50 MiB | 2.70 MiB | 17.06 MiB |
| Balanced | 193 | 50 | 243 | 16 | 8.50 MiB | 6.39 MiB | 21.06 MiB |
| Selective | 262 | 53 | 315 | 16 | 8.50 MiB | 6.39 MiB | 21.06 MiB |
| Fast + Balanced | 256 | 64 | 320 | 16 | 8.50 MiB | 6.39 MiB | 21.06 MiB |
| Fast + Selective + Balanced | 270 | 74 | 344 | 16 | 8.51 MiB | 6.39 MiB | 21.06 MiB |
| All four | 277 | 77 | 354 | 17 | 11.94 MiB | 8.59 MiB | 37.06 MiB |

**The cost of keeping three is mostly the interface.** Adding Fast and
Balanced to Selective takes 8 more scorer lines, 21 API lines, zero new
table bytes and 306 more compressed bytes here. Adding Direct to the
three costs just 10 runtime lines but needs a separate 16 MiB table and
2.20 MiB more download. Its 4 KiB label is the sample budget. Even the
four-method source tree contains just 20.5 KiB outside the byte tables.

- Lines are nonblank lines of `rustfmt` output excluding comment-only lines.
  Attributes and braces count. The source tree also includes the same
  31-line build script and 24-line smoke test in every row. For example,
  Direct totals 258 Rust lines including both. Data bytes contribute no lines.
- The source tree sums file lengths before building, excluding Git history
  and build products. Download is the actual `.crate` size. Runtime tables
  include the ASCII and Unicode repeat rates. They measure static bytes,
  independent of how many pages are resident. A MiB is 1,048,576 bytes.
- The [original generic scanner](../lab/boundary.rs) for Direct and Fast
  has 151 non-comment implementation lines. The [six-byte scanner and lookup](../lab/fold.rs)
  have 136 when excluding the other experimental lookups. The generic
  [multirate implementation](../lab/multirate.rs) has 144. These modules
  share helpers and retain other variants. The table measures what a
  standalone package actually needs under one consistent implementation.

### Where the lines go

| Implementation part | Lines | Used by |
| --- | ---: | --- |
| [Common code](../lab/small/common.rs) and digit policy | 91 | All four |
| [Four-byte scanner](../lab/small/pairs.rs) | 59 | Direct, Fast and Selective |
| [Six-byte scanner, correction and budget](../lab/small/wide.rs) | 87 | Balanced and Selective |
| [Base, four-byte correction](../lab/small/base.rs) and table declaration | 11 | Fast, Balanced and Selective |
| [Direct method](../lab/small/direct.rs) and separate table declaration | 7 | Direct |
| [Fast method](../lab/small/fast.rs) | 4 | Fast |
| [Balanced method](../lab/small/balanced.rs) | 4 | Balanced |
| [Selective method](../lab/small/selective.rs) | 14 | Selective |

Most shared code handles repeats, sampling positions, integer arithmetic
and real text boundaries. Selective needs both scanners. Its medium-input
path only uses the complete-input branch of the four-byte scanner. The
table includes the whole shared function.

## Which ideas matter?

**Direct is the simplest expression of the main idea.** Counting tokens
amounts to counting their starts. Expected counts add even when neighboring
boundaries depend on each other. For a byte triple `a b c`, ask how many
tokens start at `b` and `c` combined. Learn from observed starts where
available, then correct systematic biases against
whole-text counts. Store one quantized score. At runtime, read that score
once, advance two bytes and repeat. Add fractions before rounding. The
estimator never has to emit the two individual boundary decisions or a
token ID. The [fit](../lab/language_fit.py) uses both byte alignments
offline. See [the original explanation](boundaries.md#what-changed).

Try two eight-byte strings. Dividing by four says two for both.
With the `o200k` table, Direct produces four signed contributions,
each in units of 1/64 token. The identical first four bytes give both
strings the same two opening scores. The suffix changes the result.

| Text | Contributions from the four pairs | Sum before rounding | Direct | Exact |
| --- | --- | ---: | ---: | ---: |
| `red blue` | 71, 47, −5, 6 | 119/64 | 2 | 2 |
| `red car!` | 71, 47, −7, 63 | 174/64 | 3 | 3 |

Fitting to whole-document totals allows a negative local score to
cancel part of a nearby overestimate. These two examples illustrate
the rule. The workload comparison below measures accuracy.

**Selective has the most interesting second idea.** Choose how many
positions deserve a cheap prediction separately from how many deserve an
expensive correction. For a sampled group of four windows, score every
pair with the base table. Choose one window deterministically, compute
both corrections there and multiply them by four. Ordinary sampled
interiors average 1.5 scoring-table lookups per pair, compared with Balanced's 3.
Endpoints always get full context. The estimate depends on how
representative those windows are.

| Method | Ordinary score | Interior work on long inputs |
| --- | --- | --- |
| Direct | One learned three-byte lookup | 4 KiB, 32-byte windows |
| Fast | A separately fitted three-byte base plus a hashed four-byte adjustment | 2 KiB, 32-byte windows |
| Balanced | Fast's score plus a six-byte adjustment when its fingerprint matches | 4, 8 or 16 KiB, 64-byte windows |
| Selective | Full detail through 128 bytes, then the corrected four-byte rule through 4 KiB | Same rising budget as Balanced, 32-byte windows with one correction window per four |

The larger budgets start at 32 and 128 KiB of input. Up to seven extra
bytes can fit the detailed scan because the endpoints are handled
separately. The budget excludes neighboring context and repeat checks.

**Direct and Fast both top out at 2,048 interior scoring-table reads.**
Direct spends one read on each of 2,048 pairs. Fast spends two on
each of 1,024 pairs. On a 16 KiB document, Selective uses 3,072
and Balanced 6,144. At 128 KiB and above those become 12,288 and
24,576. These are logical lookups on the ordinary sampled path. The
processor can overlap independent loads. Cache misses also affect cost.

For already available UTF-8, each mode's ordinary work grows as
`min(input length, budget)`. They allocate no memory during counting
and use one CPU thread. A stored byte length divided by four only needs
arithmetic. Counting Unicode characters may require scanning the string.

On the everyday set, Selective used the Balanced answer on 6,580 short
texts and the Fast answer on 5,613 texts of 129–2,048 bytes. Those two
groups account for 92.6% of requests. The remaining lengths make the
case for Selective's wider sampling. Balanced won on average error across
all ten workloads. For a caller who prizes accuracy above the tenfold
speed target, it is the strongest of these four.

There is precedent for [predicting boundaries from neighboring characters](https://aclanthology.org/P11-2093/)
and for [spending fewer samples on corrections](https://people.maths.ox.ac.uk/~gilesm/files/mcqmc12_giles.pdf).
Other estimators offer [language-specific heuristics](https://github.com/johannschopplich/tokenx/blob/main/README.md)
or [a fitted model with optional sampling](https://github.com/infinigence/tokenestimate).
The distinctive engineering here is combining predictions for two token
starts into one byte, then budgeting the corrections independently. We
have no basis for a priority claim or a general unbiasedness guarantee.

## Can Direct share the table?

I changed just the 16 MiB table in the standalone Direct package to the
first 16 MiB of Fast. That substitution improved **zero of 190**
family–workload results. Everyday error went from 3.32% to 11.76%.
Long Chinese error went from 3.62% to 8.65%. The base in Fast was fitted
with its correction present. Removing the correction is a poor way to
recover Direct. This check leaves open the possibility of a new joint fit.

## How often did they meet both targets?

These are results from the [same Rust comparison](policies.md) across
19 tokenizer families. Lower time and lower weighted absolute percentage
error (WAPE) are better. Each check applies both original targets to one
family on one workload, at least 10× as fast as regular Tocolo and at most
5% WAPE. The last column covers all 50 combinations with paired timings.

| Method | Everyday time | Everyday WAPE | Long Chinese time | Long Chinese WAPE | Both goals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct 4 KiB | 93 ns | 3.32% | 0.76 µs | 3.62% | 41/50 |
| Fast | 158 ns | 2.64% | 0.87 µs | 3.94% | 42/50 |
| **Selective** | **191 ns** | **2.33%** | **1.94 µs** | **2.40%** | **49/50** |
| Balanced | 336 ns | 1.91% | 4.03 µs | 2.15% | 43/50 |

The two original test panels account for 38 of those comparisons. Selective
met both goals in all 38. Another 12 use four families on three validation
workloads. Selective's one miss was 5.42% WAPE on Qwen 4 reading. Across the
wider accuracy check of 19 families on ten workloads, Direct met the error
target in 149 of 190 cases, Fast in 169 and both Selective and Balanced in
187. These are descriptive comparisons. They reuse data already examined
during development. The ten workloads have different sizes and difficulty.

WAPE divides the sum of absolute errors by the sum of exact counts for
each family. The table averages these percentages equally across families
and uses the median of family timings on an Apple M5 Max. **An average
error below 5% does not promise that every estimate is that close.** Of
everyday inputs with at least 20 true tokens, 81.1% of Selective estimates
and 85.6% of Balanced estimates were within 5%. Use an exact count to
enforce a hard limit. For small edits on a long draft, see
[why sampling can give unstable changes](steady.md).

### CPU cost in the same comparison

The first cost column is the median within-family ratio to reading a stored
UTF-8 byte length and dividing by four. That baseline took about 0.67 ns
including the loop. The remaining columns use the hardware counters and
CPU energy attributed to the counting process by macOS. These are warm
calls with prepared Rust strings. Energy excludes the rest of the system.

| Method | Everyday time vs bytes ÷ 4 | Instructions per everyday call | CPU J per million everyday calls | CPU J per million long Chinese calls |
| --- | ---: | ---: | ---: | ---: |
| Direct | 138× | 2,294 | 0.73 | 5.92 |
| Fast | 237× | 2,889 | 1.19 | 6.24 |
| Selective | 286× | 3,598 | 1.43 | 14.47 |
| Balanced | 502× | 5,759 | 2.42 | 28.82 |
| Regular Tocolo | 8,214× | 51,008 | 34.62 | 4,841.82 |

## How the data changes package size

The number of **families** is the larger packaging decision. Here are the
smallest and largest real crates across the 19 families. The sum column
is what downloading all 19 separate packages would cost. A single-family
consumer only needs its requested family.

| Method | Smallest download | Largest download | Sum of downloads |
| --- | ---: | ---: | ---: |
| Direct | 2.03 MiB | 2.25 MiB | 41.69 MiB |
| Fast | 2.48 MiB | 2.76 MiB | 50.75 MiB |
| Balanced | 5.76 MiB | 6.45 MiB | 120.28 MiB |
| Selective | 5.76 MiB | 6.45 MiB | 120.30 MiB |
| Fast + Selective + Balanced | 5.76 MiB | 6.45 MiB | 120.30 MiB |
| All four | 7.87 MiB | 8.69 MiB | 161.76 MiB |

Adding Fast and Balanced took 168–309 compressed bytes per family
over Selective alone. The 19 sets of shared runtime tables total 400.21 MiB.
Packaging each family separately would also let Rust and other bindings
share the same per-family data without requiring every user to install
every model.

### Four ways to store Selective for o200k

| Storage | Build script | Source tree | Download | Runtime tables |
| --- | ---: | ---: | ---: | ---: |
| Original dense data | None | 21.08 MiB | 11.23 MiB | 21.06 MiB |
| Zero out impossible keys | None | 21.08 MiB | 8.66 MiB | 21.06 MiB |
| **Store differences, expand at build** | **31 lines** | **8.50 MiB** | **6.39 MiB** | **21.06 MiB** |
| Index short rows at runtime | None | 11.72 MiB | 7.74 MiB | 11.70 MiB |

- **Store differences** is the layout in the main table. Adjacent slices
  changing just the third byte often differ by a constant. The exporter
  stores those differences modulo 256 and encodes runs of equal values.
  The [build script](../lab/small/build.rs) restores every original byte
  once. The scorer still uses a single direct address. A check against
  the original SHA-256 catches any reconstruction difference.
- **Zero out impossible keys** uses UTF-8 structure. A conservative
  filter retains 6,542,452 of 16,777,216 keys, including padding and
  some impossible sequences. Cargo compresses the remaining zeros.
- **Index short rows** stores the possible predecessors for each two-byte
  suffix together. A [small index](../lab/small/compact.rs) costs one
  extra dependent lookup per scored pair. The exporter and an independent
  enumeration of UTF-8 scalar shapes agree on all 2²⁴ addresses.

The size of the final executable also depends on how the compiler shares
the constants. Using one named static for each table removed duplicate
copies after inlining. The stripped verification program with Selective
and restored dense tables occupies 21.60 MiB including its own code and
the standard library. Its short-row counterpart occupies 12.17 MiB.

### What the packaged implementations cost

I would ship the compressed differences and expand them at build time.
The extra index saves 9.36 MiB of runtime tables for Selective, but a
dependent load raises its everyday latency and energy. The compressed
differences also give the smaller download.

These are **new measurements for o200k only**. Each method ran in its
own standalone program. Dense means the build restored the original
address space. Indexed uses the short rows. The two energy columns show
CPU joules per million everyday calls.

| Method | Dense everyday | Indexed everyday | Dense CPU J/M | Indexed CPU J/M | Dense long Chinese | Indexed long Chinese |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 78.3 ns | 110.8 ns | 0.61 | 0.89 | 0.77 µs | 1.02 µs |
| Fast | 161.2 ns | 168.3 ns | 1.15 | 1.38 | 0.96 µs | 1.02 µs |
| Balanced | 343.7 ns | 390.8 ns | 2.58 | 3.07 | 4.31 µs | 5.07 µs |
| Selective | 181.8 ns | 202.5 ns | 1.38 | 1.62 | 1.90 µs | 2.35 µs |

Selective alone was 29.8× as fast as regular Tocolo on everyday inputs
and 374× as fast on the long Chinese inputs. It reached both targets on
all five o200k workloads, with 10.8× on SQL and science the closest to
the speed threshold. Fast also reached both targets on these five.
The wider 19-family comparison is what separates them.

In the three-method package, Selective took 190.9 ns and 1.95 µs.
In the four-method package it took 187.8 ns and 1.99 µs. Sharing data
makes the extra methods inexpensive to distribute. A selectable mode
can still have a small execution cost.

The Rust consumer counted borrowed strings in a single thread. A complete
scan works on eight pairs per loop iteration. A sampled six-byte scan
groups sixteen pairs together, letting the compiler see all independent
loads from a 32-byte window. All four methods use the same formulas as the
original implementations. Parsing, model resolution, build time and
process startup stay outside the timed loop.

Each result takes the median of five rounds per process, then the
median of three fresh processes. Batches targeted at least 100 ms.
For dense Selective alone, the three medians ranged from 181.2 to
183.2 ns on everyday inputs and 1.89 to 1.92 µs on long Chinese inputs.
The measurement file includes individual process medians for all five
workloads, the combined crates on both test panels and the original
benchmark including regular and sampled Tocolo. Different compilation
settings, dispatch and input storage can affect timings across programs.

## Verification and reproduction

These are private, raw-text Rust prototypes exported from the earlier
[policy study](policies.md). The [measurement file](small.json)
records file hashes, byte counts, results for all 15 nonempty subsets
on o200k and the six main packages on all 19 families in two layouts.
All six o200k example folders repack to the measured archive hashes.

The [external consumer](../lab/small_consumer.rs) checks the actual
unpacked crates against earlier outputs. It replays 180,587 texts and
559 extra cases per family, including mixed digits, repeated Unicode,
document edges and sampling thresholds. The four methods reproduce all
13,724,612 saved results on the ten workloads, plus 42,484 generated
edge results. The 83,508,306 checks across 249 builds exercise these
same cases in different arrangements. They are checks of equivalence.
The accuracy numbers still come from the original tokenizer comparisons.

The assembled library declares Rust 1.91 as its minimum and has no
external dependencies. The measured host used Rust 1.100.1 on Apple
silicon. Six o200k packages in each storage layout were also checked
for Wasm and x86-64 Linux.
Those checks establish compilation only. The timing and energy results
are local to the Mac.

### Try a package in the prepared checkout

The six ready examples and links to each scorer and interface are in
`dist/research/small/README.md`. To make another
one, choose a new directory for the [exporter](../lab/small_package.py).
It requires the local calibration tables verified by `docs/policies.json`.

```sh
python3 lab/small_package.py o200k selective target/one-counter
cargo test --manifest-path target/one-counter/Cargo.toml --locked --offline --release
```

Join names with `+` for a combined library, for example
`fast+selective+balanced`. These private combined examples start with
Selective when available. The other builds use Balanced, Fast, then
Direct in order of availability. Single-method libraries expose no mode
switch. Supply `--layout compact` for indexed rows, `--layout dense`
for the original data or `--layout zeroed` for the filtered table.
The default uses compressed differences.

### Reproduce the full comparison

Start with the [prepared study](../lab/POLICY.md), its frozen controls
and the [lab environment](../lab/README.md). Run timings on an idle
Apple silicon Mac after the builds finish. Rebuilding uses the offline
target libraries for `wasm32-unknown-unknown` and `x86_64-unknown-linux-gnu`.
The packager needs Python with its standard library, Cargo and rustfmt.
The audit also depends on NumPy and the original research tools.

```sh
python3 lab/small_benchmark.py --resume
python3 lab/small_reuse.py
python3 lab/small_meter.py --resume
python3 lab/small_report.py --check
python3 lab/small_report.py --samples
```

Use `--check` with the original measurement files. Omit that flag to
write new local results after retiming. Fresh timing samples will vary.
If needed, supply the verified processor name with `--cpu`. The
[build harness](../lab/small_benchmark.py), [table swap](../lab/small_reuse.py)
and [meter](../lab/small_meter.py) store individual records only under
`target/lab/small/`. No tokenizer, test text or private table is checked in.
