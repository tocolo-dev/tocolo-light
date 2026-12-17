# Can one address supply two answers?

We tried two ways of putting more context into a single lookup. Both
can improve accuracy over their parent estimate. Neither displaced the
[two preview modes](preview.md). The useful speedup came from changing
the way Rust reads and adds the **same** Balanced scores.

## A faster way to compute the same answer

Balanced looks at six bytes at a time and advances by two. It adds
a three-byte rate, a four-byte correction, and a six-byte correction
only when a short fingerprint matches. Our alternative expresses that
test as a conditional selection, shortens the slice as it goes, and
handles the two ends together. The compiler gets a different instruction
sequence. The original and the best alternative both process eight
pairs per inner iteration.

All four group sizes matched the original on 932,223 input and family
pairs in the four validation workloads below, plus another 286,311
in the [technical test](practical.md). The comparison covers
whole estimates, including sampled texts. It cannot prove equality for
all possible inputs.

| Workload | Original ns | Eight pairs ns | Original CPU µJ | Eight pairs CPU µJ |
| --- | ---: | ---: | ---: | ---: |
| Transfer | 284.3 | 270.4 | 2.245 | 2.034 |
| Commands and formatting | 43.2 | 40.1 | 0.322 | 0.292 |
| Around 128k tokens | 11,734 | 11,287 | 84.76 | 78.89 |

Times and CPU energy are medians for o200k, Gemma 4, Llama 4 and
Qwen 4 on one Apple M5 Max. Within those four families, transfer time
fell by 4.5–5.3% and CPU energy by 8.9–10.1%. Changing to four pairs
took 276 ns. Sixteen and 32 pairs both exceeded 316 ns. More unrolling
does not consistently help here. The original is still the frozen
preview control. These results justify a targeted change on this host
once the implementation has been checked against other targets.

## Trying smaller numbers of lookups

For the pair in the middle of `abcdef`, we used **Suffix** to look up
`bcd` and read four bytes containing a test against `e` and two scores.
The most frequent next byte in calibration gets one score. All other
next bytes get the second. This costs 64 MiB per family. [Direct](commands.md)
uses 16 MiB and looks up a single score at the same address.

**Fold** preserves the 16 MiB of three-byte rates. It packs a 16-bit
test of `a` and `f` plus two signed corrections into each slot addressed
by a hash of `bcde`. This costs 20 MiB total. [Corrected](six.md) uses
17 MiB and one correction per four-byte slot.

The [fitter](../lab/fold_fit.py) uses the same 785,258 calibration
strings as the preview. The most frequent suffix or pair is selected
by occurrence count. Both scores are fitted as adjustments to the
quantized parent and combined offline. Unseen slots preserve the parent.

| Method | Transfer error | Commands | Near 8k | Near 128k | Transfer ns | Transfer CPU µJ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 3.88% | 4.78% | 2.18% | 2.10% | 80 | 0.637 |
| Suffix | 3.48% | 4.23% | 2.10% | 1.93% | 136 | 0.948 |
| Corrected | 2.76% | 3.51% | 1.81% | 1.75% | 141 | 1.110 |
| Fold | 2.62% | 3.11% | 1.89% | 1.73% | 153 | 1.438 |
| Preview Fast | 3.02% | 3.51% | 3.18% | 3.03% | 121 | 0.945 |
| Preview Balanced | 2.09% | 2.79% | 1.50% | 1.30% | 284 | 2.245 |
| Balanced capped at 2 KiB | 2.39% | 2.79% | 3.42% | 3.29% | 243 | 1.886 |

Errors average the per-family weighted errors across 19 families on
transfer and commands, or four families on longer contexts. Timing uses
only the four families. The first four rows have the larger Balanced
budget. Fast and the last row have 2 KiB of interior samples. Shrinking
the payload cut time on 128k from 11.73 µs to 1.51 µs for Balanced,
but it then had higher error than Fast at 0.81 µs. The choice of
sample size can matter more than using additional context per pair.

[Results](fold.json) · [Rust implementation](../lab/fold.rs) ·
[Reproduction instructions](../lab/README.md#packed-lookups) ·
[Timing method](energy.md)
