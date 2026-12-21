# Training for mathematical and structured text

**The new calibration reduced Fast's weighted error from 3.97% to
2.98% and Balanced's from 4.09% to 2.87% on unseen data.** Every
family averaged below 5% with both modes. The two division rules
missed by 29–31%. Blocks had the best aggregate score here, though
Balanced still did better on most of the previous tests.

## What the changes buy

| Inputs | Texts | Bytes ÷ 4 | Characters ÷ 4 | Candidate Fast | Candidate Balanced | Blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Math | 983 | 34.98% | 34.98% | 2.73% | 2.58% | 2.60% |
| API fragments | 729 | 16.40% | 16.38% | 3.71% | 3.63% | 3.36% |
| Emoji | 889 | 49.15% | 84.33% | 1.14% | 1.11% | 1.12% |
| **All** | **2,601** | **28.69%** | **31.36%** | **2.98%** | **2.87%** | **2.78%** |

Characters means Unicode scalars. Both division rules round up.
On 35,482 counts of at least 20 tokens, **81.25%** of Fast and
**84.45%** of Balanced estimates were within 5%. On shorter inputs,
98.92% and 99.14% respectively were within one token. The worst
relative miss above that cutoff was 34.62% for both. A single emoji
sequence can contain many characters, and both estimated 17 tokens
where Mistral Large counted 26. Even on this mix, Fast underestimated
by more than 10% on 0.59% of the larger counts and Balanced on 1.45%.
Use the exact tokenizer when an underestimate would cause a failure.

Across families the worst averages were 3.81% for Fast on Mistral
Large and 3.45% for Balanced on MiniMax. Looking only at the averages
would conceal the large errors on individual requests.

## CPU cost on the same inputs

**Blocks cleared 10× for both speed and CPU energy on all 19 families.**
It used another 41 ns and 0.24 microjoules per call over Fast for a
0.21 percentage point drop in weighted error. Balanced has the
stronger track record on the earlier panels.

| Rust method | Weighted error | ns per call | CPU J per million | Speed vs regular | Lowest speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | 28.69% | ~0.68 | ~0.0041 | ~2,609× | ~2,290× |
| Characters ÷ 4 | 31.36% | 11.3 | 0.093 | 157× | 137× |
| Previous Fast with digit rule | 3.97% | 84.3 | 0.644 | 21.2× | 18.3× |
| **Candidate Fast** | **2.98%** | **83.4** | **0.644** | **21.3×** | **18.6×** |
| Fast with larger sample | 2.97% | 85.2 | 0.660 | 21.0× | 18.2× |
| Switch at 96 bytes | 3.07% | 88.5 | 0.678 | 20.1× | 17.7× |
| Switch at 128 bytes | 3.07% | 90.5 | 0.692 | 19.7× | 17.3× |
| **Blocks** | **2.78%** | **124.0** | **0.889** | **14.3×** | **12.0×** |
| Hybrid | 2.82% | 127.2 | 0.910 | 13.8× | 12.2× |
| Previous Balanced with digit rule | 4.09% | 165.2 | 1.174 | 10.8× | 9.6× |
| Refit only the residual | 3.27% | 161.6 | 1.169 | 10.9× | 9.5× |
| **Candidate Balanced** | **2.87%** | **160.7** | **1.169** | **11.0×** | **7.3×** |
| Regular Tocolo | 0% | 1,832 | 10.619 | 1× | 1× |
| Sampled Tocolo | 0% | 1,798 | 10.686 | 0.99× | 0.93× |

These are warm Rust calls on the same Apple M5 Max with a model
resolved and a borrowed string. The measurement loop accounts for
much of the byte-length time. Fast took about 123 times as long as
the stored length rule and 7.4 times as long as counting Unicode
scalars. Reading the stored byte length is constant time. Light reads
the input up to its sample budget, while counting scalars in a Rust
string scans it. Both versions of Tocolo processed each text in full.

The [meter](energy.md) uses three processes per family, five rotated
trials per process and a 100 ms batch target. It attributes CPU energy
to the process, including its worker threads. One CPU joule per million
calls equals one microjoule per call. We take separate medians of times,
energy and paired ratios across families. Dividing two medians can give
a different answer. The median regular-to-Light CPU energy ratios were
16.59× for Fast, 11.89× for Blocks and 9.06× for Balanced.

Fast and Blocks exceeded 10× speed on all 19 families. Balanced did so
on 16. Gemma 4 and Llama 4 reached 9.65× and 9.77×. Qwen 4 varied
substantially between processes, at 289, 251 and 157 ns for Balanced.
All three are retained. The two extra 16-bit load implementations
reproduced Balanced counts but took 169 and 170 ns at the median.
We kept the existing inner loop.

### Does that speedup hold on another mix?

Here we use only o200k, Gemma 4, Llama 4 and Qwen 4 for both accuracy
and speed. Each cell shows the mean family error followed by median
speed relative to regular Tocolo.

| Earlier workload | Fast | Blocks | Balanced |
| --- | ---: | ---: | ---: |
| Programming, SQL, translations | 3.00% / 19.2× | 2.71% / 13.4× | 2.60% / 10.2× |
| SQL and science | 3.88% / 13.9× | 3.52% / 10.5× | 3.33% / 8.0× |
| Technical | 3.48% / 19.7× | 2.88% / 12.8× | 2.61% / 9.7× |
| Mixed | 3.31% / 31.8× | 2.63% / 18.7× | 2.32% / 14.3× |
| Commands and formatting | 5.06% / 40.8× | 4.46% / 33.7× | 4.12% / 26.8× |
| Assembled 128k contexts | 2.95% / 861× | 1.53% / 79.0× | 1.31% / 61.6× |

On those assembled long contexts, regular Tocolo used about 10.1 CPU
cores and took 709 µs. Sampled Tocolo used about 11.4 cores and took
438 µs with 0.78% error. Light took 0.83 µs for Fast, 8.99 µs for
Blocks and 11.53 µs for Balanced on one core each. Ratios this large
depend on very long inputs and bounded reading. The [intact document
test](documents.md) has much shorter typical inputs.

## What changed

[Repeated formulas and escaped JSON](structure.md) highlighted
weaknesses in the earlier two-mode preview. We added training on
generated material and kept separate controls for the new
[digit rule](numbers.md) and fitting the longer correction alone.

The [generator](../lab/machine_inputs.py) creates recursive mathematical
expressions, serialized objects, arrays of numerical values, Unicode
symbol combinations, varying digit alphabets and paths. Some symbol
sequences have no assigned glyph. None of these synthetic strings
uses a tokenizer dictionary. We exclude duplicates and overlapping
passages with previous data before computing the training labels.
Of 49,500 generated strings, 65 failed the blank or duplicate check.
The 49,435 retained strings bring the training total to 894,014.

| Comparison | What stays fixed | What changes |
| --- | --- | --- |
| Previous | [Revised preview](field.md) | Nothing |
| Digit rule | All parameters | Only GLM-4 and GLM-5 route mixed digits through ordinary scores |
| Residual | Digit rule and previous Fast | Refit the last 4 MiB of Balanced |
| Candidate Fast | Digit rule and scoring loop | Refit the 17 MiB of shared parameters |
| Candidate Balanced | Digit rule and scoring loop | Refit all 21 MiB |
| Blocks | Candidate Fast tables | One fingerprinted correction per four bytes |
| Hybrid | Same two calibrated loops | Use Blocks between 129 and 8,191 bytes, Balanced elsewhere |

The [alternative block](lean.md) needs its own 4 MiB table. It can
share the 17 MiB with Fast. The hybrid needs both 4 MiB tables, for
25 MiB per family. We also tested the [96- and 128-byte switches](field.md)
using the new tables and two ways to read each two-byte correction
in Balanced. The latter must preserve all counts.

## What helped

The digit rule alone made no difference on this test. Refitting only
the longer correction lowered Balanced error to 3.27%. Refitting both
tables lowered it to 2.87%. This last step cut math error to 2.58%
and emoji error to 1.11%. Fast became slightly worse on API fragments,
moving from 3.60% to 3.71%.

In 2,000 paired bootstrap samples, the 95% interval for the drop
relative to the previous calibration with the same digit rule was
0.88–1.11 percentage points for Fast and 1.11–1.33 for Balanced.
The interval for Balanced minus Fast spanned zero, from −0.25 to
+0.11 points. Blocks beat Balanced by 0.03–0.19 points on this mix.
Each draw resampled 2,118 units within the three sources, keeping
each math problem with its solution and sharing the draw across
methods and tokenizers. The intervals cover variation within these
sources. A single API specification cannot capture the variation
across services.

### Validation on previously seen workloads

| Data | Previous Fast | Candidate Fast | Previous Balanced | Candidate Balanced | Blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Structured stress cases](structure.md) | 3.44% | 1.89% | 3.19% | 1.62% | 1.64% |
| [Numbers](numbers.md) | 3.63% | 0.21% | 3.50% | 0.25% | 0.24% |
| [Programming, SQL, translations](field.md) | 3.02% | 3.04% | 2.62% | 2.62% | 2.74% |
| [SQL and science](queries.md) | 4.07% | 4.08% | 3.55% | 3.55% | 3.74% |
| [Technical text](practical.md) | 3.66% | 3.69% | 2.76% | 2.77% | 3.07% |
| [Mixed inputs](transfer.md) | 2.99% | 3.03% | 2.08% | 2.10% | 2.38% |
| [Commands and formatting](commands.md) | 3.54% | 3.55% | 2.82% | 2.82% | 3.10% |
| Assembled 8k contexts | 3.17% | 3.18% | 1.50% | 1.50% | 1.64% |
| Assembled 128k contexts | 2.94% | 2.95% | 1.29% | 1.31% | 1.53% |

The assembled contexts use the four representative families. The
other rows use 19. The previous modes are the revised preview, before
the [numeric guard](numbers.md). For the pure numbers test that guard
alone took Balanced from 3.50% to 0.31%. On mixed and technical text
the new tables cost up to 0.04 percentage points. This argues for
preserving the earlier tables as a comparison. See the independent
[document test](documents.md) for results on natural long contexts.

## Sources set aside for confirmation

* [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)
  provides 500 problems and solutions. We keep the two fields separate.
* The [Stripe OpenAPI specification](https://github.com/stripe/openapi/blob/5c8a12aa590678845b5c19de47378aa099ff78bf/openapi/spec3.json)
  provides 1,538 schemas and 431 paths. We encode each with its name
  as compact UTF-8 JSON. Shared boilerplate leads to exclusions.
* The [Unicode 16 conformance list](https://www.unicode.org/Public/emoji/16.0/emoji-test.txt)
  provides 3,781 fully qualified emoji sequences. We shuffle them,
  try 1,024 standalone and concatenate the rest into short strings.
  A single sequence can include several Unicode scalars.

The [reader](../lab/confirm_inputs.py) pins files and random seeds.
The exclusion step covers previous training, previous tests and
the added synthetic training strings. The [manifest](../lab/machine_inputs.json)
records the hashes of the resulting inputs and labels. The
[benchmark](../lab/confirm_benchmark.py) then freezes the executable,
scoring policy and [parameters](../lab/machine_parameters.json)
before estimating these texts. The comparison was committed in
`3a8e2e8`. The 316 blank or duplicate fields and 1,257 overlapping
passages excluded left 879,161 UTF-8 bytes. The surviving fields are
500 problems, 483 solutions, 728 schemas, just **one path**, 708 single
emoji and 181 concatenations. No conclusion about API paths in
general follows from that one case.

All 49,419 counts from regular Tocolo matched tiktoken or Hugging
Face Tokenizers using the local reference definition for each family.
The independent count checks use the same tokenizer assets. Model
aliases receive no extra votes.

All error rates use absolute differences, divided by the total
reference tokens for each family, then averaged across families.
The primary results characterize this particular mix. Large schemas
can have far more influence than individual emoji. We report each
source separately and also give each request one vote in the
per-request statistics. All measurements cover raw text only.

[Results](confirm.json) · [Reproduction](../lab/README.md#synthetic-training-and-independent-confirmation)
