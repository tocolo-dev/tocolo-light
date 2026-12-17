# Can we get below 5% without losing a 10× speedup?

**Yes on the difficult SQL and science workload that motivated this
experiment.** On the four timed families, changing Fast's training
data brought weighted error down from 6.09% to 3.86%. Both runs took
about 49 ns per input. Reusing Balanced's extra lookup on short inputs
provided several intermediate options. A 128-byte cutoff got down to
3.59% at 66 ns. Its margin above the 10× goal was narrow.

The workloads on this page are all **validation**. The [earlier study](queries.md)
identified the problems. The tables here let us screen several solutions.
These results also depend on the source mix. A small overall error can
conceal larger misses on individual fields and individual texts.

## What changed in training

We added 21,489 titles from [Daily Papers](https://huggingface.co/datasets/hysts-bot-data/daily-papers)
and 14,000 [generated examples](../lab/technical_inputs.py) of table
definitions and inserts. We removed duplicates and overlaps with prior
inputs. No evaluation rows were added. Only the title field was used
from Daily Papers. It is primarily about machine learning and adjacent
research. The generated statements vary names, punctuation, types,
casing, numbers, dates and layout.

The previous SELECT calibration now has complementary examples of
other statements. The revised set contains 844,579 texts and 88,745,980
positions across the two alignments. We [refitted](../lab/technical_fit.py)
the same 17 MiB of Fast parameters and 4 MiB of additional Balanced
parameters. The revised Balanced scan uses the [eight-pair loop](fold.md).

The **six-family** pilot includes o200k, Gemma 4, Llama 4, Qwen 4,
DeepSeek and Mistral Small 4. We selected the last two to probe earlier
failures. For each family, error is the sum of absolute token misses
divided by total reference tokens. We average the family percentages.

| Validation subset | SELECT Fast | Revised Fast | SELECT Balanced | Revised Balanced |
| --- | ---: | ---: | ---: | ---: |
| BIRD queries | 4.21% | 3.76% | 3.35% | 3.06% |
| Gretel queries | 5.64% | 5.32% | 5.13% | 4.96% |
| Gretel definitions and data | 7.41% | 2.64% | 5.66% | 2.60% |
| SciDocs titles | 8.57% | 7.22% | 7.51% | 6.06% |
| SciDocs abstracts | 2.72% | 2.55% | 1.88% | 1.90% |
| Commands and formatting | 4.63% | 4.65% | 3.73% | 3.75% |

We recovered much of the accuracy lost on table definitions. Scientific
titles remain challenging. The [dictionary](queries.md) still has a
substantial advantage there. The figures also show two small regressions.

## Other ways to spend a lookup

In `abcdef`, the [original Fast](preview.md) estimates token starts
at `c` and `d`. It reads a rate at `bcd` and a correction at a hash of
`bcde`. Balanced also reads a correction conditioned on all six bytes.

* **Five bytes** keeps the earlier Direct rates. The second lookup
  uses a hash of `abcde`. We also tried `bcdef`, ignoring the same bit
  that distinguishes case in ASCII letters, and keeping only the
  high three bits of the outer bytes. They are all single masks and
  a multiply at runtime. Each [projection](../lab/stencil.rs) uses
  16 MiB plus a 2 MiB adjustment. Its base is separate from Fast's.
* **Four-byte blocks** advance four bytes, scoring `b` through `e`
  together. The two Fast lookups see `abcd` and `cdef`. They share one
  six-byte adjustment to the sum. A [plain adjustment](../lab/block.rs)
  adds 2 MiB to revised Fast. Another layout uses a short fingerprint
  and costs 4 MiB extra. Both keep the actual text edges. If just
  one pair remains, the second pair contributes zero.
* **Length switch** uses revised Balanced through the stated cutoff
  and again at 8 KiB and above. For lengths in between, it uses the
  cheaper pair scoring with Balanced's larger sample budget. It needs
  only the existing 21 MiB. The [512-byte experiment](windows.md) also
  tried a version without switching back for long texts.

| Six-family error | SQL and science | Technical | Mixed | Commands |
| --- | ---: | ---: | ---: | ---: |
| Original Fast | 6.47% | 3.93% | 3.20% | 4.62% |
| Original Balanced | 5.19% | 2.94% | 2.25% | 3.72% |
| Revised Fast | 4.00% | 3.91% | 3.17% | 4.65% |
| Revised Balanced | 3.49% | 2.93% | 2.24% | 3.75% |
| Five bytes | 4.13% | 3.32% | 2.61% | 4.35% |
| Four-byte blocks | 3.81% | 3.43% | 2.60% | 4.21% |
| Four-byte blocks with fingerprint | 3.68% | 3.27% | 2.52% | 4.08% |
| Switch at 64 bytes | 3.90% | 3.80% | 2.80% | 4.14% |
| Switch at 128 bytes | 3.73% | 3.76% | 2.75% | 3.86% |
| Switch at 512 bytes | 3.59% | 3.74% | 2.64% | 3.75% |

On 470,484 short text and family pairs, [independent Python sums](../lab/stencil_report.py)
using the fitting code agreed with Rust for every projection and block
layout. This check covers non-run inputs beginning in ASCII through
2 KiB. The Rust tests also exercise non-ASCII runs, NULs, incomplete
blocks and sampled scans.

## Which tradeoffs are worthwhile?

Timing uses the **four** original representatives, excluding DeepSeek
and Mistral. This table reports their accuracy on SQL and science only.
Speed and CPU energy ratios use each family's own regular Tocolo run,
then take the median. A larger ratio is better. A smaller time or CPU
energy per call is better. Results come from one [Apple M5 Max](energy.md).

| Rust method | Error | ns per text | CPU µJ per text | Speed vs regular | CPU energy ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 7.72% | 30.8 | 0.230 | 22.0× | 18.3× |
| Original Fast | 6.09% | 49.0 | 0.364 | 13.9× | 11.6× |
| Revised Fast | 3.86% | 49.1 | 0.365 | 13.9× | 11.6× |
| Five bytes | 4.01% | 50.4 | 0.378 | 13.4× | 11.2× |
| Switch at 64 | 3.77% | 54.7 | 0.400 | 12.5× | 10.6× |
| Four-byte blocks | 3.67% | 60.7 | 0.449 | 11.3× | 9.4× |
| Switch at 128 | 3.59% | 65.8 | 0.474 | 10.4× | 9.0× |
| Switch at 512 | 3.43% | 79.6 | 0.573 | 8.5× | 7.4× |
| Revised Balanced | 3.34% | 87.0 | 0.619 | 7.8× | 6.8× |
| Original Balanced | 4.85% | 92.1 | 0.691 | 7.3× | 6.1× |
| Blocks with fingerprint | 3.52% | 156.2 | 1.049 | 4.3× | 4.0× |
| Regular Tocolo | 0% | 677.0 | 4.203 | 1.0× | 1.0× |

The worst speedup for the 128-byte switch was 10.06×, close enough to
the target that ordinary run variation matters. A cutoff of 64 bytes
left more headroom and saved CPU energy. The plain block adjustment
improved accuracy at an intermediate cost. Its fingerprint variant was
surprisingly slow on this host, even using a wider loop.

On [mixed inputs](transfer.md), revised Fast and Balanced took 125
and 279 ns, reaching 32.4× and 14.4× regular Tocolo. On the
[technical set](practical.md) the same two modes reached 19.7× and
9.7×. Near 128k tokens they took 0.81 and 11.58 µs with 2.94% and
1.29% error. The five-byte variant at 6.55 µs and 1.40% was competitive
for long contexts. It brings a separate calibration cost if offered
alongside the two existing modes.

For the next comparison we kept both revised modes, the five-byte and
plain block methods and switches at 96 and 128 bytes. The 96-byte test
checks whether we can gain a little speed margin. The revision has
the same two-mode Rust interface as the [original preview](preview.md).

[Complete pilot](stencil.json) · [Procedure](../lab/README.md#training-with-titles-and-table-definitions) ·
[Mask fitter](../lab/stencil_fit.py) · [Block fitter](../lab/block_fit.py)
