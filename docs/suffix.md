# What does one more bit buy?

**Keeping four more bits in one lookup reduced average error from
3.32% for Direct to 2.43% on the new everyday inputs.** That beat
Fast in each of 19 families. Three bits reached 2.63%, essentially
even with Fast. Balanced had the lowest error here and required
21 MiB per family, compared with 256 MiB for the widest lookup.

**The adjacent four-bit layout improved error, time and CPU energy
over Fast in all 19 families on everyday text.** It used 89% of
Fast's time and 88% of its energy. Long contexts reversed the speed
advantage. It used 140% of Fast's time on long Chinese inputs and
141% on intact documents. Keep this option for further work on
shorter requests to a single active tokenizer. [Selective](selective.md)
met both targets across all families on the long test.

## Cost of the table reads

These are warm calls on borrowed text. One CPU joule per million
calls is one microjoule per call. The speed column compares everyday
throughput with regular Tocolo. All the lookup variants achieved at
least 10× speed for every family on both workloads.

| Method | Everyday ns | CPU J per million | Speed | Long Chinese µs | CPU J per million |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 90.4 | 0.713 | 61.1× | 0.764 | 5.85 |
| Two bits, flat | 116.9 | 0.894 | 47.1× | 0.966 | 7.25 |
| Three bits, flat | 137.5 | 1.012 | 40.4× | 1.115 | 8.04 |
| Four bits, flat | 162.0 | 1.150 | 34.2× | 1.303 | 9.05 |
| **Four bits, adjacent** | **141.4** | **1.037** | **39.1×** | **1.236** | **8.64** |
| Four bits, packed | 166.0 | 1.401 | 33.5× | 1.544 | 10.23 |
| Balanced to 128 bytes, then packed four bits | 192.2 | 1.533 | 28.8× | 1.554 | 10.21 |
| Fast | 158.5 | 1.176 | 34.9× | 0.875 | 6.13 |
| Balanced | 335.9 | 2.397 | 16.4× | 4.047 | 28.50 |
| Regular Tocolo | 5,540 | 34.21 | 1× | 769.6 | 4,788 |

The two-, three- and four-bit flat layouts each executed about 2,306
instructions per everyday call. Their median CPU cycles grew from
512 to 605 to 716. Moving related four-bit scores next to one another
increased the instruction count to 2,914 but reduced cycles to 620.
This is consistent with locality mattering more than a handful of
extra address operations. We did not measure cache misses directly.

The flat layouts worked best at two and three bits. At four bits
the adjacent layout was fastest on both sets. Every layout for a
given width has identical counts. On the four-family pilot, adjacent
four bits used less time and CPU energy than Fast in each family
on programming, SQL and translations, SQL and science, math and APIs,
and the mixed test. Error only improved in two families on the SQL
and science test and two on the math and API test.

Use `python3 lab/scorecard.py --test suffix --relative fast --all-methods`
for all of the layouts and `--test suffix-long` for the longer inputs.

## Accuracy on the new inputs

Everyday covers 13,169 texts. The other set contains 309 long Chinese
contexts. The last column shows how many families met the 5% weighted
error target on the long test. All Light rows did so for all 19 on
the everyday inputs.

| Method | Everyday error | Long Chinese error | Long families ≤5% |
| --- | ---: | ---: | ---: |
| Bytes ÷ 4 | 22.32% | 24.98% | 0/19 |
| Characters ÷ 4 | 34.22% | 60.96% | 0/19 |
| Direct | 3.32% | 3.62% | 13/19 |
| Two bits | 2.85% | 3.81% | 12/19 |
| Three bits | 2.63% | 3.61% | 12/19 |
| Four bits | 2.43% | 3.39% | 15/19 |
| Balanced through 128 bytes, then three bits | 2.59% | 3.61% | 12/19 |
| Balanced through 128 bytes, then four bits | 2.40% | 3.39% | 15/19 |
| Fast | 2.64% | 3.94% | 12/19 |
| Balanced | 1.91% | 2.15% | 19/19 |

Four bits improved over Fast by 0.206 percentage points on everyday
text, with a 95% paired interval from 0.141 to 0.273. On long contexts
the gain was 0.545 points, with an interval from 0.259 to 0.814.
Three bits had no clear advantage over Fast on everyday text. Its
interval ran from a 0.077-point gain to a 0.056-point loss.

For individual everyday counts of at least 20 tokens, four bits
landed within 5% in 80.1% of cases, compared with 79.8% for Fast
and 85.6% for Balanced. Four bits had lower error on traditional
Chinese reading than Balanced, 1.55% against 1.72%. On the long
news inputs its error reached 5.65%, worse than Direct at 4.71%
and Balanced at 3.41%.

Switching the four-bit version to Balanced through 128 bytes mainly
helped on very short inputs. For fewer than 20 reference tokens
the share within one token grew from 86.5% to 89.8%. Even so, on
the longer everyday counts the number of underestimates by over 10%
increased from 2,256 to 2,579. A lower overall error can hide that
kind of risk.

## Why test all three widths?

The first comparison used four families and the existing validation
inputs. Each entry is weighted error. The switch uses Balanced on
inputs of up to 128 bytes, then the four-bit score.

| Validation set | Direct | Two bits | Three bits | Four bits | Switch | Fast | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Programming, SQL and translations | 3.58% | 3.17% | 3.00% | 2.84% | 2.76% | 3.00% | 2.60% |
| Math, API and emoji | 3.07% | 3.27% | 3.02% | 2.88% | 2.87% | 2.96% | 2.71% |
| SQL and science | 4.93% | 4.42% | 4.11% | 3.90% | 3.61% | 3.88% | 3.33% |
| Technical | 3.85% | 3.66% | 3.53% | 3.35% | 3.31% | 3.48% | 2.61% |
| Mixed | 4.07% | 3.64% | 3.40% | 3.15% | 3.09% | 3.31% | 2.32% |
| Commands and formatting | 6.70% | 5.98% | 5.55% | 5.23% | 4.24% | 5.06% | 4.12% |
| Structured | 1.44% | 1.53% | 1.63% | 1.66% | 1.66% | 1.83% | 1.51% |
| Digits | 0.05% | 0.08% | 0.15% | 0.16% | 0.16% | 0.04% | 0.06% |
| Intact documents | 3.66% | 3.57% | 3.43% | 3.29% | 3.29% | 4.00% | 2.57% |

Additional context can introduce errors. On the structured test
every increase in address width hurt. On the shorter commands,
switching to Balanced for the smallest inputs made more difference
than going from two to four extra bits.

## From 24 bits to 28

[Direct](quad.md) reads four bytes, `a b c d`, at each step. It
estimates the number of token starts in `b c` from one integer
selected by `a b c`. Then it advances by two bytes. The
[neighbor test](projection.md) found that the low bits of `d` can
help even when all three earlier bytes stay in the address.

The [fitter](../lab/suffix_fit.py) first reproduces the two-bit
case. It then gives each score two children that inherit its value.
The next bit of `d` selects a child. A learned adjustment changes
only the addresses seen during training. We start that adjustment
with the errors at known token boundaries, then fit against total
counts in both alignments using the same regularization at each
width. Rounding happens offline. At runtime, each step still needs
just one table read.

| Extra low bits of `d` | Active addresses during fitting | Space per family |
| ---: | ---: | ---: |
| 0 | Original Direct | 16 MiB |
| 2 | 1,627,338 | 64 MiB |
| 3 | 2,149,736 | 128 MiB |
| 4 | 2,687,291 | 256 MiB |

All widths preserve Direct's treatment of endpoints, repeated runs,
numbers and its 4 KiB sampling budget. We also tried two switches
that run the existing Balanced path through 128 bytes, then use
either the flat three-bit score or the packed four-bit score.
Each switch needs both sets of parameters.

## Keeping related scores together

The [Rust implementation](../lab/suffix.rs) compares three ways to
read exactly the same score. Write `t` for the little-endian 24-bit
integer from `a b c` and `r` for the selected bits of `d`. With `w`
extra bits there are `2^w` possible values of `r`.

* **Flat** reads the byte at `t + (r << 24)`. The raw input word
  only needs a mask. Two related scores can be 16 MiB apart.
* **Adjacent** transposes the table once before the benchmark and
  reads the byte at `(t << w) + r`. Scores for one prefix are now
  neighbors.
* **Packed** reads four or eight adjacent scores in one 32- or
  64-bit load, then shifts to select one byte. For the four-bit
  layout, the top bit of `r` first selects half of a 16-byte row.

These operations are safe Rust. The comparison worker holds multiple
layouts to check every result. A standalone implementation would
need just one. The transposition, startup and table loading are
outside the timed loop.

## Checks and interpretation

The four-family pilot uses the nine existing validation sets. The
four-bit version beat Fast on six of those, so we extended the
comparison to all three widths on the [separate, unused inputs](policies.md#what-was-held-out)
across 19 families. We froze the fitting code, scoring rules and
methods in `df73db7` before opening either new result. We give each
family the same weight when averaging error and use medians for time,
CPU energy and per-family speed ratios on an Apple M5 Max. See [CPU measurements](energy.md)
and [single-call latency](latency.md).

The [audit](../lab/suffix_report.py) compares the original controls
on every input and the three equivalent layouts at all three widths.
A [generated edge test](../lab/check_suffix.py) also checks 1,566
strings each for four tokenizer families. It includes empty strings,
embedded NULs, runs, mixed scripts and lengths near sampling cutoffs.
A separate calculation recovers integer predictions from the Python
training representation for ordinary texts up to 4 KiB. It excludes
all-digit strings and single-character runs. This verified 636,852
counts on the nine validation groups and another 244,283 across
the two new groups for each width. Paired 95% intervals on
the two new groups resample source items 2,000 times. Related fields
and translations stay together in each repeat.

[Aggregate results](suffix.json) · [Reproduction](../lab/POLICY.md#more-information-in-the-same-lookup)
