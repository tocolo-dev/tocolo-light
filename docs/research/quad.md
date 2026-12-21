# How far can a single lookup go?

**The improved training made Direct a serious candidate again.**
On 42,343 programming, SQL and translation inputs its weighted error
went from 5.21% to 3.69%. Stride improved from 5.99% to 4.36% and
Patch from 5.19% to 4.23%. The gains depend on the workload.
On the mixed test, Direct changed little and both Stride and
Patch got worse.

## Across 19 tokenizer families

| Workload | Stride | Direct 4 KiB | Through 128 | Fast | Blocks | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Programming, SQL and translations | 4.36% | 3.69% | 3.28% | 3.04% | 2.74% | 2.62% |
| Math, API fragments and emoji | 4.70% | 3.19% | 3.17% | 2.98% | 2.78% | 2.87% |
| SQL and science | 6.06% | 5.29% | 4.47% | 4.08% | 3.74% | 3.55% |
| Technical prompts | 4.61% | 4.21% | 4.13% | 3.69% | 3.07% | 2.77% |
| Mixed prompts | 4.59% | 3.87% | 3.72% | 3.03% | 2.38% | 2.10% |
| Commands and formatting | 5.67% | 4.82% | 3.21% | 3.55% | 3.10% | 2.82% |
| Structured stress cases | 2.38% | 1.65% | 1.65% | 1.89% | 1.64% | 1.62% |
| Digits | 0.37% | 0.24% | 0.24% | 0.21% | 0.24% | 0.25% |
| Intact documents | 5.09% | 3.48% | 3.48% | 3.86% | 2.84% | 2.52% |

**Through 128** spends extra work only on the shortest inputs.
For SQL and science that raised the number of families below 5%
weighted error from 5 to 19. On the programming, SQL and translation
test, the percentage of individual predictions within one token for
texts shorter than 20 tokens went from 83.9% to 91.3%. For longer
texts the share within 5% went from 65.3% to 71.0%. Balanced achieved
92.4% and 76.8% respectively.

Direct gets twice the sample budget of Fast. At equal 2 KiB budgets
Direct had 4.03% error on documents, compared with 3.86% for Fast.
The greater coverage more than made up for its simpler prediction on
that particular set.

### Two other ways to score four bytes at a time

| Method | Programming, SQL and translations | Math, API and emoji | Mixed | Documents |
| --- | ---: | ---: | ---: | ---: |
| Patch | 4.23% | 5.90% | 4.02% | 4.40% |
| Flank | 4.40% | 7.35% | 4.20% | 4.95% |
| Quad 4 KiB | 3.82% | 5.65% | 3.32% | 4.63% |

Combining the two corrections gave a useful gain on mixed prompts.
On math and emoji even the combined version lagged Direct by
2.46 percentage points. This is one reason to test varied workloads.

## Time and energy on short inputs

On the 42,343 programming, SQL and translation inputs, **Direct 4 KiB
needed 3.1% of regular Tocolo's time and 3.8% of its CPU energy**.
It was still about 56 times the cost in time of using a stored byte
length. For a more accurate estimate, Through 128 took only 5 ns less
than Fast. The two methods offer similar tradeoffs here.

| Method | Weighted error | ns/call | CPU J/million | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 16.88% | 0.68 | 0.0047 | ~1,837× |
| Unicode characters ÷ 4 | 21.66% | 15.47 | 0.106 | 80.0× |
| Patch | 4.23% | 31.59 | 0.241 | 39.4× |
| Stride | 4.36% | 32.15 | 0.235 | 38.3× |
| Direct 2 KiB | 3.77% | 37.63 | 0.278 | 32.8× |
| **Direct 4 KiB** | **3.69%** | **38.21** | **0.285** | **32.5×** |
| Flank | 4.40% | 54.84 | 0.372 | 22.6× |
| Through 128 | 3.28% | 56.31 | 0.406 | 21.9× |
| Fast | 3.04% | 61.16 | 0.452 | 20.4× |
| Quad 4 KiB | 3.82% | 68.11 | 0.476 | 18.2× |
| Blocks | 2.74% | 88.01 | 0.622 | 14.1× |
| Balanced | 2.62% | 115.58 | 0.818 | 10.7× |
| Regular Tocolo | 0% | 1,236 | 7.51 | 1× |

The three timing columns are separate medians over 19 families.
The slowest family speedup for Direct 4 KiB was 26.3×. All Light
rows above met both goals on all 19 families except Balanced, which
reached 10× on 16. Sub-nanosecond times include loop overhead.

### Does the ordering change with input length?

These measurements use only o200k, Gemma 4, Llama 4 and Qwen 4.
Each entry shows mean family error followed by median nanoseconds
per call, with the same families for both quantities.

| Inputs | Direct 4 KiB | Through 128 | Fast | Balanced |
| --- | ---: | ---: | ---: | ---: |
| SQL and science | 4.93% / 31 | 4.19% / 50 | 3.88% / 50 | 3.33% / 88 |
| Math, API and emoji | 3.07% / 48 | 3.03% / 54 | 2.96% / 83 | 2.71% / 161 |
| Technical | 3.85% / 109 | 3.78% / 129 | 3.48% / 191 | 2.61% / 389 |
| Mixed | 4.07% / 80 | 3.92% / 97 | 3.31% / 122 | 2.32% / 274 |
| Documents | 3.66% / 782 | 3.66% / 779 | 4.00% / 847 | 2.57% / 3,607 |

On SQL and science the switch cost as much time as Fast and had more
error. On intact documents, Direct beat Fast on both error and time.
Every document was above the 128-byte cutoff, so the two Direct
variants with a 4 KiB budget returned identical counts. See the
[fresh comparison](policies.md) and the [address experiments](projection.md).

## What each method reads

A lookup gives an integer prediction of how many tokens start in the
central bytes. We sum those predictions before rounding. More context
helps distinguish common sequences that one table cannot see. It also
adds arithmetic and data reads.

| Method | Central bytes per step | Lookups per step | Tables per family | Interior budget |
| --- | ---: | ---: | ---: | ---: |
| Stride | 3 | 1 | 16 MiB | 3 KiB |
| Direct | 2 | 1 | 16 MiB | 2 or 4 KiB |
| Patch | 4 | 2 | 2 MiB | 4 KiB |
| Flank | 4 | 2 | 5 MiB | 4 KiB |
| Quad | 4 | 3 | 6 MiB | 2 or 4 KiB |
| Candidate Fast | 2 | 2 | 17 MiB | 2 KiB |
| Blocks | 4 | 5 | 21 MiB | 4–16 KiB |
| Candidate Balanced | 2 | 3 | 21 MiB | 4–16 KiB |

* **Direct** keeps a full byte pair and its left neighbor. **Stride**
  uses the same address width to store three bytes at a time.
  Both use the previous Rust loops with new parameters.
* **Patch** scores groups of four. It keeps both central bytes and
  the highest two bits of each outer byte. One additional lookup
  uses a hash of all four bytes to correct that estimate.
* **Flank** replaces that hash table with a correction using six
  bytes, one neighbor on each side of the four central bytes. A
  one-byte fingerprint has to match to apply the correction.
  **Quad** uses both corrections. These are [new Rust
  loops](../lab/quad.rs). They process eight disjoint blocks at
  a time, with real context at sample edges.
* **Through 128** uses [Blocks](confirm.md) through 128 bytes and
  Direct 4 KiB above that. It evaluates only the selected method.

Budgets exclude boundary handling, lookaround and checks for repeated
characters. The table sizes describe the primary and correction data
for the individual estimators. A comparison executable holding all
variants at once needs more memory.

## Controls

The same [synthetic and natural calibration](confirm.md#what-changed)
feeds the five [new fits](../lab/quad_fit.py). Recalibrating the older
designs helps distinguish a better loop from a better training set.
Old Direct, Stride and Patch are rescored with the same
[decimal rule](numbers.md) as the new fits.

The [audit](../lab/quad_report.py) reconstructs integer scores from
the Python training layout for ordinary inputs up to 2 KiB on the
field, confirmation and technical panels. It excludes repeated
characters and digit-only shortcuts from this check. Rust tests
exercise the boundaries, sampling and the handling of short tails.
The new worker must also reproduce all applicable frozen controls.

All nine workloads have already been seen. These are validation
results. Error is the mean of the 19 within-family weighted absolute
percentage errors. Timing uses the [process energy meter](energy.md)
with three fresh processes and five rotations per process on an
Apple M5 Max. All candidate implementations run on the caller thread.

[Aggregate report](quad.json) · [Reproduction](../lab/README.md#direct-stride-and-disjoint-four-byte-estimates)
