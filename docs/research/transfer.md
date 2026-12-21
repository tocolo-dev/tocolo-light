# How well did the frozen preview travel?

We [froze the new Rust preview](../lab/preview_parameters.json), its
comparison methods and the test procedure before scoring 24,642 new texts.
Across 19 independently checked tokenizers, weighted error was **3.02%
for Fast** and **2.09% for Balanced**. Even the highest family averages
were under 3.5%. Unlike a family average, the error on a single prompt
can be much higher.

[Run the private preview](preview.md) · [How it works](six.md) ·
[Reproduce](../lab/README.md#independent-transfer-panel) · [All results](transfer.json)

## Reading the results

Weighted error divides the sum of absolute token misses by the total
number of reference tokens, then averages those percentages across
families. A method with 2% error missed roughly 20 tokens for every
1,000 counted. It might overcount one document and undercount another.
Both count as errors.

Timings start with a Rust `&str` and a ready estimator. CPU energy is
attributed to the process by macOS, including any worker threads.
One joule per million calls equals one microjoule per call. We used
three processes with five timed batches per method in each. Numbers
in the speed column are medians of paired within-family ratios on
an Apple M5 Max. A higher speed ratio is better. Smaller numbers in
the other columns are better. See the [measurement details](energy.md).

## Same input, same tokenizer, different methods

| Method | Weighted error | ns per call | CPU J per million calls | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Known UTF-8 bytes ÷ 4 | 25.93% | ~0.68 | ~0.0046 | ~6,000× |
| Unicode scalars ÷ 4 | 29.39% | 25.7 | 0.181 | 158× |
| [V2 Fast](v2.md) | 5.21% | 85.6 | 0.631 | 48.0× |
| V2 Balanced | 4.72% | 161 | 1.216 | 25.2× |
| [Three-byte stride](stride.md) | 4.50% | 62.4 | 0.459 | 65.5× |
| [Direct](commands.md) | 3.88% | 81.1 | 0.610 | 50.2× |
| Corrected, larger budget | 2.76% | 143 | 1.073 | 28.4× |
| **Preview Fast** | **3.02%** | **123** | **0.916** | **33.0×** |
| **Preview Balanced** | **2.09%** | **290** | **2.189** | **14.0×** |
| Balanced, dictionary through 48 bytes | 2.05% | 316 | 2.279 | 12.8× |
| Balanced, both alignments through 4 KiB | 2.00% | 491 | 3.737 | 8.2× |
| Tocolo sampled | 0% | 4,207 | 24.32 | 1.0× |
| Tocolo regular | 0% | 4,049 | 24.42 | 1.0× |

The slowest within-family speedups were 25.8× for Fast and 10.9× for
Balanced. The three-byte stride remains interesting for speed. Its worst
family reached 5.14% error. Direct had a worst family error of 4.37% on
this mix and 7.14% on [short commands](six.md). These are internal
alternatives. The private preview keeps just the two highlighted modes.

Both division rules round up. Dividing an existing byte length needs
no data reads from the text. The tiny measured time includes dispatch
and loop overhead. Counting Unicode scalars scans the UTF-8 bytes in Rust.
Some other runtimes cache character lengths.

### Why did sampled Tocolo take as long as regular?

This pinned Tocolo version defaults to at least 32 windows of 1,024
bytes, with at most a quarter of the input available to them. Its
`requires_full_count` check falls back to ordinary counting when
`floor(effective_bytes / 4) <= 32,768`. The first eligible length
is **131,076 bytes**, just above 128 KiB. The longest new text here
was 45,374 bytes. All sampled counts on this panel matched the full
reference. The two operations do comparable work on these inputs.

### Short commands and long contexts

The following are **earlier validation inputs**, replayed through the
same executable as the new panel. Commands cover all 19 families.
Long inputs cover o200k, Gemma 4, Llama 4 and Qwen 4. The 660 texts
near 8k and 40 near 128k mix grouped and interleaved content. The
largest set has only 20 pairs of arrangements.

| Workload | Method | Weighted error | µs per call | CPU µJ per call |
| --- | --- | ---: | ---: | ---: |
| 24,275 commands and formatting cases | Fast | 3.51% | 0.026 | 0.18 |
| | Balanced | 2.79% | 0.044 | 0.31 |
| | Tocolo sampled | 0% | 1.08 | 6.52 |
| | Tocolo regular | 0% | 1.06 | 6.29 |
| Around 8k tokens | Fast | 3.18% | 0.92 | 5.98 |
| | Balanced | 1.50% | 5.52 | 39.1 |
| | Tocolo sampled | 0% | 263 | 1,622 |
| | Tocolo regular | 0% | 263 | 1,618 |
| Around 128k tokens | Fast | 3.03% | 0.83 | 5.61 |
| | Balanced | 1.30% | 12.09 | 80.8 |
| | Tocolo sampled | 0.78% | 442 | 11,140 |
| | Tocolo regular | 0% | 704 | 24,107 |

Fast caps its sampled interior at 2 KiB. Its runtime can be similar
across very different lengths. Balanced allows up to 16 KiB. The older
V2 Balanced achieved 1.22% error on the four-family 128k comparison.
The newer method's advantage is most apparent on shorter multilingual
inputs. Tocolo uses its parallel and SIMD features. The two preview
modes run on one thread.

## Other libraries

Every method below processes the same 24,642 texts. Each section uses
one target tokenizer. The comparison includes whatever the library
does inside its own runtime once texts and estimators are ready.
These numbers compare implementations as measured. The [Python and Node
follow-up](bridge.md) measures calls to Light inside those two runtimes.
The native comparisons here do not isolate
a programming language's contribution or include an FFI crossing.

| o200k target | Runtime | Weighted error | ns per call | CPU J per million |
| --- | --- | ---: | ---: | ---: |
| Characters ÷ 4 | Python | 25.31% | 29 | 0.22 |
| [ToCount 0.5](https://github.com/openscilab/tocount/tree/v0.5), English | Python | 16.28% | 321 | 2.52 |
| ToCount, all languages | Python | 18.09% | 324 | 2.53 |
| ToCount, default | Python | 30.74% | 64,178 | 454.14 |
| [ZLogic token-calibrator 1.0.1](https://github.com/zlogic-labs/token-calibrator/tree/ef0e5485c27ec050e6b6f0111d44ddd74df1bed7) | Python | 16.67% | 69,210 | 420.51 |
| [TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1) | Node | 12.76% | 12,032 | 89.44 |
| Preview Fast | Rust | 3.45% | 122 | 0.91 |
| Preview Balanced | Rust | 2.46% | 289 | 2.18 |
| Tocolo sampled | Rust | 0% | 3,937 | 23.12 |
| Tocolo regular | Rust | 0% | 3,939 | 22.99 |

Balanced was closer than TokenX on 19,375 texts. TokenX was closer
on 2,444, with 2,823 ties. On this mix TokenX in Node took about 42×
as long and 41× the CPU energy of Balanced in Rust. ZLogic used its
built-in GPT-4o preset for the shared o200k tokenizer. Domain calibration
could change the result. ToCount's English and all-language linear fits
target o200k. Its default is a general estimator.

| Kimi target | Runtime | Weighted error | ns per call | CPU J per million |
| --- | --- | ---: | ---: | ---: |
| Bytes ÷ 4 | Go | 23.75% | ~1 | ~0.008 |
| [TokenEstimate 0.1.0](https://github.com/infinigence/tokenestimate/tree/v0.1.0), Kimi K2 | Go | 13.40% | 2,033 | 12.97 |
| TokenEstimate, sampled | Go | 13.49% | 1,518 | 10.11 |
| Preview Fast | Rust | 3.10% | 122 | 0.92 |
| Preview Balanced | Rust | 2.06% | 293 | 2.19 |
| Tocolo sampled | Rust | 0% | 4,490 | 27.90 |
| Tocolo regular | Rust | 0% | 4,850 | 26.90 |

The local Kimi reference is K2.6. Balanced was closer than the standard
TokenEstimate preset on 20,635 texts, with 2,132 ties and 1,875 wins
for TokenEstimate. The runtime versions were CPython 3.13.1,
Node 22.17.0 and Go 1.27.4. A [different application mix](four.md)
gives different gaps. No single input distribution represents every use.

## Who benefits?

| Source | Texts | Bytes ÷ 4 | Fast | Balanced |
| --- | ---: | ---: | ---: | ---: |
| [Aya](https://huggingface.co/datasets/CohereLabs/aya_evaluation_suite) human instructions and answers in seven languages | 3,423 | 35.85% | 2.20% | 1.84% |
| [XNLI](https://huggingface.co/datasets/facebook/xnli) short sentences in fifteen languages | 14,621 | 30.67% | 4.87% | 3.95% |
| [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) turns and serialized histories | 6,137 | 22.85% | 2.89% | 1.82% |
| [GitHub REST API](https://github.com/github/rest-api-description/tree/38eaa94c7f7a337dc780266c49e85ab360bc52d2) schemas and operations | 461 | 13.32% | 3.50% | 2.17% |

Giving each of the four sources equal weight raises Fast to 3.36% and
Balanced to 2.44%. The hardest XNLI language averages for Balanced
were Chinese (6.51%), Russian (6.00%), German (5.20%) and Spanish
(5.12%). Short sentences place a premium on getting within one token.
Even within a language the source matters. On Chinese Aya texts the
average was 4.89%.

We removed 804 empty or duplicate texts and 1,811 overlapping passages
using the [existing overlap filter](../lab/transfer_inputs.py).
The retained samples include related translations and prompts and
answers from the same conversation. The test overrepresents short
sentences. It measures generalization to these four sources. Results
now inform further development, so subsequent experiments treat this
panel as validation.

All 468,198 reference counts agreed with an independent run of
tiktoken or Hugging Face tokenizers, using the same tokenizer data
and excluding special tokens and templates. Each distinct family
gets one vote. The largest Balanced error was 2.46% on o200k, shared
here by GPT-4o and GPT-5.5. Gemma 4 had 2.24%, Llama 4 had 2.31%,
Qwen 4 had 2.28% and Kimi had 2.06%. Separate [archived
requests](recorded.md) examine provider behavior.

### Can the divisor alone fix this?

Balanced was closer than bytes ÷ 4 on 406,388 model and input pairs,
tied on 34,813 and further away on 26,997. Bytes ÷ 4 overestimated
by 10.56% in aggregate while its absolute errors reached 25.93%.
The comparable numbers for characters ÷ 4 were +1.21% and 29.39%.
An estimate can look close on a monthly sum and still be a poor guide
to an individual prompt.

Even after seeing **all answers**, the best single prediction for
each family and each byte length would still miss by 9.07%. Changing
the divisor cannot beat this on this dataset. Using the Unicode scalar
count alone gives a 12.85% lower bound. Using both lengths together
gives 3.22%. These [best-case floors](world.md#can-we-beat-dividing-by-four-without-touching-the-contents)
include many lengths that occur just once. They do not predict
out-of-sample performance.

## How often is a single estimate close?

This table pools the 468,198 model and input pairs by **actual** token
count. A request can fall into different bins for different tokenizers.

| Actual tokens | Pairs | Fast within 5% | Balanced within 5% | Balanced average absolute miss |
| --- | ---: | ---: | ---: | ---: |
| 1–19 | 156,126 | 35.7% | 41.8% | 0.79 tokens |
| 20–99 | 212,772 | 67.9% | 76.4% | 1.41 |
| 100–499 | 67,755 | 85.9% | 93.9% | 4.37 |
| 500–1,999 | 29,952 | 86.1% | 97.0% | 13.82 |
| 2,000 or more | 1,593 | 84.9% | 95.3% | 50.48 |

Below 20 tokens, being within 5% requires the exact integer. Allowing
one token of error, Fast reached 78.6% and Balanced reached 84.4%.
The worst Balanced miss there was nine tokens.

Of the 312,072 pairs of at least 20 tokens, 82.2% of Balanced counts
were within 5%. The 90th percentile absolute relative error was 7.4%,
the 99th was 15.0%, and the worst was 45.9%. Balanced undercounted
by more than 10% on 1.56% of these pairs. Fast reached 73.6% within
5%, and bytes ÷ 4 reached 10.1%. Individual tails matter even for
a method with a low average error.

## What happens near a limit?

We tried a host policy for **soft limits**. Run Balanced first. If its
estimate is within two tokens plus a tenth of the limit rounded up, ask
Tocolo for the exact count. A false acceptance means the real count
exceeds the budget. A false rejection means a prompt that fits was
turned away. Each row covers all 468,198 comparisons.

| Limit | Exact checks | False accepts before → after | False rejects before → after | ns per call |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 12,816 (2.74%) | 304 → 6 | 684 → 3 | 425 |
| 512 | 8,033 (1.72%) | 121 → 2 | 458 → 0 | 509 |
| 2,048 | 1,047 (0.22%) | 21 → 0 | 87 → 0 | 385 |

Longer borderline cases cost more to verify. This is why checking fewer
cases at 512 tokens still took longer than checking more at 128. The
largest missed overrun after fallback was 49 tokens at the 512-token
limit. At 2,048, only 1,465 pairs were actually over budget. Zero observed
misses there give no guarantee. For a **hard limit**, count the final
assembled request with the actual tokenizer and include its framing,
tools and attachments.

See also the [technical holdout](practical.md), which shows why the
Balanced speedup can fall below 10× on a different mix of inputs.
