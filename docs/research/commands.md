# Short commands, accents and repeated formatting

The earlier [dictionary experiment](pieces.md) exposed large errors on
decomposed accents and visually repetitive input. **Keeping the same loops
and changing the offline data cut error from 5.47% to 2.23% on 24,275 new
texts** with a 64-byte cutoff. The set combines 23,591 localized commands
and 684 synthetic formatting cases. On the commands alone, the reduction
was from 3.10% to 2.52%.

A cutoff is a routing decision. Through 64 UTF-8 bytes the dictionary
scans the entire text from left to right. Beyond that size, Corrected
estimates token starts with a pair of table lookups per two bytes and
samples long inputs. Mistral Legacy uses Corrected at all lengths because
we lack aligned source pieces for it.

## What changed

- Added 81,489 examples after exclusions, drawn from the training split of
  [MASSIVE 1.0](https://github.com/alexa/massive) and generated inline runs
  of punctuation, spacing and box drawing characters. Both the dictionary
  and boundary estimates learned from these examples.
- Qwen 3, Qwen 3.5, MiniMax and Command A specify NFC normalization in
  their pinned tokenizer files. A letter with two accents can be stored
  as a single scalar, a partially composed letter plus an accent, or
  separate scalars. During training we added byte sequences that normalize
  to the same observed piece. The scanner itself does no normalization.
  For the other 15 families the expanded and physical scans agree on
  every input. This covers many common spellings without implementing full
  Unicode normalization.
- We tried deciding when to use the dictionary by predicting the count
  first or looking for non-ASCII characters. On the earlier requests, a
  fixed 80-byte cutoff had lower error and latency than checking whether
  Corrected predicted 16 tokens or fewer in the intermediate size range.
  The non-ASCII rule was slightly faster with slightly higher error.

## New commands and formatting

These statistics cover all 19 tokenizer families. The 64-byte path
cleared 10× on 17. The two exceptions were Gemma 4 at 7.59× and cl100k
at 8.98×. A 48-byte cutoff brought 18 families over 10×. Corrected by
itself was at least 21× faster in every family. Its error exceeded 5%
on o200k, Gemma 4, Llama 4 and Mistral Large.

| Rule | Mean error | Worst family | ns per text | CPU J per million | Median speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 39.30% | 48.30% | ~0.7 | ~0.005 | ~1,550× |
| Scalars ÷ 4 | 54.61% | 68.15% | 9.6 | 0.060 | 108× |
| Direct | 4.78% | 7.14% | 18.8 | 0.133 | 55.7× |
| Corrected | 3.51% | 5.51% | 25.5 | 0.184 | 40.7× |
| Through 48 B | 2.57% | 4.02% | 70.0 | 0.397 | 14.9× |
| **Through 64 B** | **2.23%** | **3.39%** | **90.3** | **0.486** | **11.7×** |
| Through 96 B | 1.87% | 2.63% | 113.8 | 0.591 | 9.3× |
| Predicted short | 2.06% | 2.76% | 100.7 | 0.571 | 10.7× |
| Tocolo sampled | 0% | 0% | 1,058 | 6.585 | 0.98× |
| Tocolo regular | 0% | 0% | 1,036 | 6.403 | 1× |

The new commands come from 480 matched development IDs per locale.
The previous applications and requests used other IDs from the test split.
All three groups share the same source. The synthetic cases have different
surrounding text and run lengths from calibration. We screened for earlier
inputs, blank records, duplicates and overlapping passages before scoring.
Independent encoders reproduced all 461,225 raw reference counts.

| Input | Texts | Bytes ÷ 4 | Earlier 64 B | New Corrected | New 64 B | New 96 B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Commands | 23,591 | 34.69% | 3.10% | 4.10% | 2.52% | 2.09% |
| Spaces and invisible characters | 333 | 57.36% | 32.18% | 1.13% | 1.04% | 0.98% |
| Symbols and line drawings | 351 | 59.93% | 9.24% | 1.22% | 1.14% | 1.08% |

On 464 Vietnamese commands with Qwen 3.5, the earlier hybrid had 20.48%
weighted error. The new hybrid had 1.83%. Its full dictionary scan gave
0.63%. Average error on the 51 command locales stayed under 5% in 49 of
them with the 64-byte cutoff. Russian was worst at 7.24%. Through 96 bytes,
all 51 were below 5% on average. For the 64-byte rule and inputs with at
least 20 tokens, the mean family 99th percentile error was 14.52% and the
largest error was 68.70%. For shorter inputs, 94.75% were within a token.
A hard cap still warrants exact counting.

## What happens on a mix with longer inputs?

Here the earlier 44,911 requests are validation. Error uses all 19 families.
Time and energy use the median across o200k, Gemma 4, Llama 4 and Qwen 4.

| Rule | Error | ns per text | CPU J per million | Median speedup vs Tocolo |
| --- | ---: | ---: | ---: | ---: |
| Direct | 5.10% | 38 | 0.281 | 46.4× |
| Earlier Corrected | 3.98% | 63 | 0.459 | 28.8× |
| **New Corrected** | **3.70%** | **63** | **0.461** | **28.8×** |
| New Corrected capped at 512 B | 4.61% | 47 | 0.337 | 38.1× |
| New Corrected capped at 1 KiB | 3.96% | 55 | 0.400 | 32.8× |
| Through 32 B | 3.55% | 79 | 0.536 | 22.8× |
| Through 48 B | 3.36% | 101 | 0.637 | 18.0× |
| Earlier 64 B | 3.33% | 121 | 0.733 | 15.0× |
| **New 64 B** | **3.22%** | **120** | **0.737** | **15.1×** |
| Through 80 B | 3.13% | 135 | 0.806 | 13.4× |
| Through 96 B | 3.06% | 147 | 0.866 | 12.3× |
| Through 128 B | 2.98% | 166 | 0.949 | 10.9× |
| Dictionary on the whole text | 1.41% | 520 | 2.602 | 3.5× |
| Tocolo sampled | 0% on timed families | 1,831 | 11.150 | 0.98× |
| Tocolo regular | 0% | 1,811 | 11.006 | 1× |

The worst example from this validation set, a Llama 4 input with repeated
nonbreaking spaces, improved from 435 to 132 against 118. A reply with block
drawing characters went from 1,469 to 576 against 566 for Mistral Legacy.
The largest relative miss across inputs with 20 or more tokens fell from
268.64% to 69.02%. The headline average on older sets barely moved. On the
13,712-text mixed panel, Corrected went from 2.57% to 2.56%. On FLORES it
went from 3.11% to 3.09% and on the Wikipedia paragraphs stayed at 1.88%.
Mistral Large remains above 5% on FLORES.

A 512-byte sampling budget works much less well on 40 mixed 128k contexts.
The median error over four families was 7.33% at 198 ns. The 1 KiB budget
gave 4.42% at 402 ns, 2 KiB gave 3.01% at 831 ns, and 16 KiB gave 1.79% at
6.44 µs. The updated weights cost 0.02 percentage points of accuracy here.
Regular Tocolo took 704 µs, sampled 450 µs at 0.78% error. These are small
validation samples and exclude input conversion.

## How to read the numbers

Each family's weighted error divides the sum of absolute misses by the
number of reference tokens. We average those family percentages equally.
Speedups are medians of within-family ratios. [CPU energy](energy.md) uses
the task counters on one Apple M5 Max, including worker CPU use. One
microjoule per call equals a joule per million calls. These are warm loops
on prepared UTF-8, with three processes and five trials targeting 100 ms
each. All new work stays in the private lab.
[Reproduce the runs](../lab/README.md#command-training-and-unicode-variants)
or inspect the [aggregate report](commands.json).
