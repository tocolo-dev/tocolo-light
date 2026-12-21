# Can we make dictionary matching cheaper?

For these experiments we kept the [SQL calibration](queries.md) fixed.
We tested overlapping prefix probes, sampling short windows, and changing
the algorithm based on input length. All six sets were already used in
earlier experiments. Treat these as validation results. The [next pilot](stencil.md)
changes the training data and compares other lookup schemes.

## Prefix matching

The [greedy dictionary](pieces.md) chooses the longest available piece,
then advances by that many bytes. Each new lookup depends on the last.
The [alternative](../lab/jump.rs) looks up three- through seven-byte
prefixes at once. A collision or a possible longer piece sends the
query back to the dictionary. Short tails also use the original walk.
Both versions use the same fallback for Mistral Legacy, where the
dictionary was unreliable.

The 8 MiB auxiliary index matched the original result on **2,177,673**
text and family pairs. This is agreement with our approximate dictionary,
which can disagree with full tokenization. A 2 MiB version uses 14-bit
fingerprints. It changed 272 counts, with a maximum difference of 20
tokens. The timing excludes constructing either index.

| On SQL and science | ns per text | CPU µJ per text | Speed vs regular |
| --- | ---: | ---: | ---: |
| Original dictionary | 381 | 2.01 | 1.81× |
| Extra index | 621 | 2.97 | 1.11× |
| Short fingerprints | 551 | 2.86 | 1.25× |
| Regular Tocolo | 689 | 4.23 | 1× |

Extra probes made this slower. On the mixed set the original dictionary
also won, taking 1.52 µs versus 2.39 µs for the index and 2.12 µs for
the fingerprints. We kept the original walk for the next comparison.

## How far can a little dictionary go?

A [window](../lab/window_pieces.rs) covers 64 bytes, with up to 12 bytes
of earlier context to help align the scan. A piece can cross the window
at either end. We give it credit proportional to the number of bytes
inside, rounded to 1/1024 of a token. We extrapolate the total once.
Budgets exclude lookaround. Short inputs still use the whole dictionary.

| Per call around 128k tokens | Weighted error | µs | CPU µJ |
| --- | ---: | ---: | ---: |
| 128 dictionary bytes | 20.01% | 0.27 | 1.24 |
| 256 | 15.66% | 0.61 | 2.74 |
| 512 | 7.74% | 1.22 | 5.47 |
| 1,024 | 6.25% | 2.49 | 11.18 |
| 2,048 | 3.61% | 5.67 | 24.86 |
| 4,096 | 2.31% | 14.11 | 61.94 |
| Entire dictionary scan | 0.41% | 1,593 | 8,388 |
| Fast with SELECT calibration | 3.02% | 0.82 | 5.75 |
| Balanced with SELECT calibration | 1.31% | 11.94 | 82.77 |
| Regular Tocolo | 0% | 698 | 23,715 |

The most accurate dictionary budget tested took longer than Balanced.
A 512-byte sample used roughly the energy of Fast for more than twice
the error. The unsampled dictionary had the best accuracy of these
estimates, but regular Tocolo's parallel tokenizer finished sooner.

## Switching at 512 bytes

We also tested 512 as the input length where a [simple branch](../lab/middle.rs)
changes the scoring rule. These variants reuse the original Fast weights
and a six-byte correction refitted on SELECT examples. The correction
runs through 512 bytes. Above that, use the Fast lookup with the larger
Balanced budget. One variant restores the correction from 8 KiB
upwards. The last two rows below also use the dictionary on very short
strings.

| Mixed texts | Weighted error | ns | CPU µJ | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Fast with SELECT calibration | 3.30% | 124 | 0.92 | 32.3× |
| Always apply the refitted correction | 2.33% | 282 | 1.99 | 14.2× |
| Switch at 512 bytes | 2.84% | 178 | 1.29 | 22.4× |
| Also restore from 8 KiB | 2.77% | 183 | 1.32 | 21.8× |
| Restore and use dictionary through 96 bytes | 2.58% | 280 | 1.73 | 14.2× |
| Restore and use dictionary through 160 bytes | 2.45% | 364 | 1.97 | 11.1× |

Restoring the longer context looks useful here. It lowered error from
1.75% to 1.30% on the 128k set at an extra 5.18 µs. The 96-byte dictionary
option helps short technical prompts. On SQL and science it brought
error down from 4.55% to 3.74%, but the speedup fell from 8.44× to
3.61×. We carried the switch forward into the [technical pilot](stencil.md)
without the dictionary.

All tables on this page use the same four timed families, o200k, Gemma 4,
Llama 4 and Qwen 4. Errors average absolute misses divided by reference
tokens per family. Times and CPU energy are medians across families on
one [Apple M5 Max](energy.md). Speedup is the median within-family
ratio. The [aggregate data](windows.json) also include accuracy on 19
families for the four short and mixed sets, and additional validation
near 8k tokens.

[Reproduction instructions](../lab/README.md#prefix-matching-and-bounded-dictionary-scans)
