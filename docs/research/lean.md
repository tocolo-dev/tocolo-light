# Fewer lookups per block

**Learning three scores together nearly matched Fast on short inputs.**
On SQL and science it had 4.08% error versus 4.00% for Fast. Giving it a
larger sample budget helped on long inputs. We also learned five scores
together and compared that with adding a single correction to an existing
Fast table. Neither approach matched the accuracy of revised Balanced
on all the workloads.

## What changed

The [earlier pilot](stencil.md) found that sharing a correction between
two pairs saved a lookup. It also found a surprisingly large cost for
checking that the slot contained the intended context. This round
separates the cost of that check from the quality of the fit.

* **Stride** uses one address per three input bytes. **Direct** uses
  one per two bytes. We kept their loops and retrained both with the
  844,579 [technical training examples](../lab/technical_fit.py).
  The earlier versions used different training sets.
* **Three** looks up two three-byte rates and one shared correction
  based on six bytes. This scores four central bytes at a time.
  **Five** adds a four-byte correction for each pair. In both cases the
  [fit](../lab/lean_fit.py) updates all the scores together. Their
  total table sizes are 20 and 21 MiB per family, respectively.
* **Fixed Fast plus one correction** keeps the 17 MiB from Fast and
  learns just one correction per block. It can share those tables with
  Fast. A fingerprint checks for a match before adding the correction.
  A mismatch contributes zero. Short tails and actual document ends
  are included in all the block implementations.

## Accuracy

These are **validation** results. Each entry averages the weighted
absolute error across o200k, Gemma 4, Llama 4, Qwen 4, DeepSeek and
Mistral. The 8k and 128k columns use just the first four families.
The six-family results differ a little from the
[full 19-family comparison](field.md).

| Method | Short texts | SQL and science | Technical | Mixed | Commands | 8k | 128k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier Stride | 5.93% | 9.87% | 4.85% | 4.63% | 13.72% | 3.28% | 3.66% |
| Revised Stride | 4.22% | 5.87% | 4.78% | 4.61% | 7.20% | 3.20% | 3.49% |
| Earlier Direct | 5.21% | 8.22% | 4.51% | 4.03% | 6.17% | 2.18% | 2.10% |
| Revised Direct | 3.63% | 5.10% | 4.40% | 3.91% | 6.21% | 2.07% | 1.99% |
| Revised Fast | 2.99% | 4.00% | 3.91% | 3.17% | 4.65% | 3.17% | 2.94% |
| Three | 3.01% | 4.08% | 3.75% | 2.93% | 4.41% | 1.81% | 1.70% |
| Fixed Fast plus one correction | 2.71% | 3.68% | 3.27% | 2.52% | 4.08% | 1.64% | 1.51% |
| Five | 2.66% | 3.68% | 3.54% | 2.56% | 3.95% | 1.76% | 1.62% |
| Revised Balanced | 2.61% | 3.49% | 2.92% | 2.24% | 3.74% | 1.50% | 1.29% |

Stride takes up to 128 interior windows of 24 bytes plus the ends.
Fast caps its payload at 2 KiB. Direct, the four-byte blocks and
Balanced use 4, 8 or 16 KiB depending on length. The long comparisons
therefore measure both the algorithm and the amounts read.

## How to check a fingerprint

We kept each original control and built alternatives from an
[isolated copy](../lab/lean_benchmark.py) of the common loop.
Each two-byte slot contains an eight-bit fingerprint and a signed
correction. The control tests the fingerprint and then reads the
correction. Our [selection tests](../lab/select.rs) tried multiplying
by the equality flag, masking using the difference between tags and
reversing the byte order. The word variants explicitly read a
little-endian 16-bit value first. On the tested ARM build this helped
the compiler emit a single halfword load for each such slot.

All **16,777,216** combinations of slot contents and incoming tags
matched the original selection. We also checked the implementations
over 943,660 input and family pairs. On 785,724 short, ordinary
cases an independent reconstruction from the training layout checked
the quantized predictions. The latter excludes all-digit strings,
repeated scalars, untested panels and inputs above 2 KiB.

## Time and energy

The next tables use **four** families for timing and accuracy. Results
are medians on one M5 Max, with the [same CPU protocol](energy.md) as
the earlier field study. Each pair of entries below gives nanoseconds
and CPU microjoules for one text. All rows give identical estimates.

| Checking the tag | Short texts | SQL and science | Mixed |
| --- | ---: | ---: | ---: |
| Original block loop | 199.6 / 1.338 | 158.7 / 1.056 | 437.4 / 2.982 |
| Multiply by match | 93.2 / 0.705 | 71.0 / 0.534 | 227.5 / 1.709 |
| Mask | 91.3 / 0.661 | 69.8 / 0.505 | 222.5 / 1.589 |
| Reverse byte order | 93.1 / 0.707 | 70.3 / 0.534 | 227.9 / 1.711 |
| **16-bit load and multiply** | **87.5 / 0.624** | **66.5 / 0.475** | **210.5 / 1.487** |
| 16-bit load and mask | 89.2 / 0.640 | 67.5 / 0.490 | 212.8 / 1.523 |

The change in how the match is expressed made the largest difference.
Reading both bytes together saved a little more time. On mixed inputs
the fastest block implementation cost roughly half the time and energy
of the previous version. The plain version without a fingerprint was
only 9 ns faster. Code generation can change on a different compiler
or CPU.

| On short texts | Weighted error | ns per text | CPU µJ | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Revised Stride | 4.19% | 31.9 | 0.234 | 36.9× |
| Revised Direct | 3.60% | 37.9 | 0.285 | 31.0× |
| Three | 2.98% | 59.2 | 0.420 | 19.8× |
| Revised Fast | 2.97% | 61.3 | 0.454 | 19.3× |
| Fixed Fast plus one correction | 2.69% | 87.5 | 0.624 | 13.4× |
| Five | 2.64% | 88.3 | 0.626 | 13.3× |
| Revised Balanced | 2.60% | 116.3 | 0.820 | 10.2× |
| Regular Tocolo | 0% | 1,170 | 7.253 | 1.0× |

Three was competitive with Fast here. On mixed inputs it saved 0.22
percentage points of error at an extra 19 ns. On the 128k workload
it cost **6.14 µs** compared with **0.82 µs** for Fast, with 1.70%
versus 2.94% error. Their sample budgets are very different.

| Fixed Fast plus one correction | Error | Speed vs regular | Lowest speedup | CPU energy ratio vs regular |
| --- | ---: | ---: | ---: | ---: |
| Short texts | 2.69% | 13.41× | 11.55× | 11.62× |
| SQL and science | 3.52% | 10.19× | 9.94× | 8.92× |
| Technical | 2.86% | 12.76× | 11.77× | 10.94× |
| Mixed | 2.60% | 18.92× | 15.36× | 15.64× |
| Commands | 4.45% | 33.99× | 20.84× | 30.46× |
| Near 128k tokens | 1.51% | 79.07× | 59.32× | 404.33× |

Ratios divide regular Tocolo's cost by Light's within the same family.
The 9.94× minimum on SQL is close enough to the target for run variation
to matter. Regular Tocolo can parallelize large inputs, which helps
explain the larger energy ratio on the longest row. We included this
block version in the next test because it can share the Fast tables
and performed consistently across workloads.

[Aggregate results](lean.json) · [Procedure](../lab/README.md#three-and-five-lookups-per-block)
