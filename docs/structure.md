# Where a prompt stops looking like prose

The two revised estimates are usually much closer than a fixed divisor
on machine-generated text. **Large average improvements can hide a
serious miss on one type of input.** The digit and emoji cases below
prompted a [separate investigation](numbers.md).

## Stress test

We generated 16 strings per category at three target lengths, 64,
1,024 and 6,144 UTF-8 bytes. Complete rows, escaping and array delimiters
can make a string a little longer. The [generator](../lab/structure_inputs.py)
uses different deterministic seeds for every case. The result is 720
strings totaling 1,747,323 bytes, with no duplicate or overlap exclusions.
These synthetic data are deliberately unrepresentative. Within each
row, the longest strings generally carry the most weight.

Two reference paths agreed on all 13,680 counts. We ran the frozen
[revised modes](field.md) as well as the original modes and selected
[block experiments](lean.md). This table averages per-family weighted
absolute errors across the 19 verified tokenizers. The last column
shows the highest family error for Balanced. Lower is better.

| Text as supplied | Bytes ÷ 4 | Characters ÷ 4 | Fast | Balanced | Worst Balanced family |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base64 | 64.73% | 64.73% | 1.21% | 0.96% | 1.63% |
| Hexadecimal | 63.34% | 63.34% | 0.80% | 0.54% | 0.80% |
| Hyphenated IDs | 65.90% | 65.90% | 1.02% | 0.72% | 0.92% |
| Decimal digits | 49.63% | 49.63% | 4.74% | 4.74% | 45.03% |
| Floating-point arrays | 62.48% | 62.48% | 3.39% | 3.28% | 7.22% |
| CSV | 59.23% | 59.23% | 2.29% | 2.18% | 5.11% |
| Compact JSON | 47.70% | 47.70% | 4.42% | 4.72% | 14.13% |
| ASCII-escaped JSON | 56.45% | 56.45% | 7.58% | 6.04% | 11.80% |
| Timestamps and log lines | 55.56% | 55.56% | 1.85% | 1.25% | 3.18% |
| URLs | 50.48% | 50.48% | 3.08% | 3.30% | 8.00% |
| Mixed-case identifiers | 59.84% | 59.84% | 3.41% | 3.16% | 7.91% |
| Markdown tables | 55.62% | 55.62% | 1.08% | 1.08% | 5.96% |
| Repeated punctuation around headings | 46.34% | 46.34% | 5.09% | 3.01% | 7.10% |
| Repeated mathematical notation | 55.38% | 55.38% | 9.60% | 9.79% | 17.14% |
| Emoji sequences | 48.25% | 85.59% | 6.77% | 6.77% | 31.90% |
| **All stress cases** | **58.01%** | **60.11%** | **3.44%** | **3.19%** | **5.27%** |

These are raw text counts. Base64 in a string is different from an
image or sound clip supplied to a [multimodal request](media-lab.md).
The emoji cases use ten motifs including joined sequences, flags, skin
tones and variation selectors. The math example repeats one fraction
and radical pattern with variable coefficients. Neither type is an
estimate of typical conversation or mathematical prose.

Balanced overestimated those math expressions by 9.79% on average.
The error was 10.00%, 9.45% and 9.85% by increasing length. A mistake
in a repeated local pattern can scale with the whole string, even when
there is no sampling. Changing only the sample budget is unlikely to
fix that kind of systematic error.

[Aggregate results](structure.json) · [Procedure](../lab/README.md#structured-stress-inputs)
