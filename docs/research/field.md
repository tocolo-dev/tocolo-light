# Does the revision generalize?

**Both modes beat the 5% target on every family on this new test.** Fast
averaged **3.02%** weighted error across 19 tokenizers and Balanced
**2.62%**. The worst family averages were 3.16% and 2.78%, both on
MiniMax. The biggest improvement came from SQL. For individual short
prompts, 5% is still an ambitious goal.

## What changed and what was held out

The [technical pilot](stencil.md) added paper titles and generated
table definitions and inserts to the training mix. Fast kept its
counting loop. Balanced adopted the [eight-pair implementation](fold.md)
of its six-byte scoring rule. We kept the original preview and
[committed the comparison](../lab/field_bench.rs) in `79faf89` before
estimating the new texts. The [snapshot](field.json) pins the
executable, sources, tables, reference counts and adapter builds.
The earlier tests now serve as validation.

We drew 5,000 rows from [CQADupStack Programmers via MTEB](https://huggingface.co/datasets/mteb/cqadupstack-programmers),
keeping titles and bodies separate. We drew 6,400 rows from
[SQL Create Context](https://huggingface.co/datasets/b-mc2/sql-create-context),
separating the question, table description and SQL answer. We also took
one side of each [PAWS-X test pair](https://huggingface.co/datasets/google-research-datasets/paws-x),
alternating sides consistently across the seven languages. These are
translations of related content. The [input filter](../lab/field_inputs.py)
removed 698 blank or duplicate fields and 159 overlapping passages.

That left **42,343 texts**, 8,249,838 UTF-8 bytes and **804,517**
text and family pairs. We checked raw counts from pinned Tocolo against
tiktoken on six families and Hugging Face Tokenizers on thirteen. All
matched. The adapters and Rust use the same o200k family for GPT-4o and
GPT-5.5. Model aliases do not get extra weight. These checks use local
tokenizers. Hosted request totals can include framing, tools, media and
special tokens. See the [separate media checks](media-lab.md) and
[recorded requests](recorded.md).

Weighted error is the sum of absolute differences divided by the total
reference count, calculated per family, then averaged across families.
That answers how large the errors were relative to the workload.
The individual success rates below give each text and family pair
one vote.

## Why length alone can look surprisingly good

The character rule's **signed** error averaged just **+0.62%** by
family. Its **absolute** error was **21.66%**. Undercounts can cancel
overcounts when checking only the grand total. On inputs of at least
20 tokens, only 13.0% of its estimates were within 5%.

Even allowing a different answer for every input length and every
family, chosen with full knowledge of the test answers, the lowest
possible error here is 8.88% using UTF-8 length, 13.77% using Unicode
scalar length and **7.29% using both**. The [length bound](world.md#can-we-beat-dividing-by-four-without-touching-the-contents)
takes the best median at every occupied key. It applies to deterministic
estimators that see only those lengths and the family on this dataset.
This is a direct reason to inspect some of the content.

## Where the estimates work

| Input | Texts | Bytes ÷ 4 | Characters ÷ 4 | Original Fast | Original Balanced | Revised Fast | Revised Balanced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Programming titles | 5,000 | 30.28% | 30.25% | 5.86% | 4.67% | 5.62% | 4.51% |
| Programming bodies | 4,976 | 16.64% | 16.62% | 1.88% | 1.50% | 1.82% | 1.46% |
| SQL questions | 6,346 | 15.32% | 15.60% | 4.11% | 3.34% | 4.07% | 3.33% |
| SQL definitions | 6,340 | 13.72% | 13.75% | 20.19% | 17.82% | 4.21% | 3.81% |
| SQL answers | 6,360 | 17.96% | 18.16% | 8.85% | 7.74% | 3.94% | 4.34% |
| Translated sentences | 13,321 | 16.13% | 36.74% | 4.82% | 4.19% | 4.81% | 4.19% |
| **Total** | **42,343** | **16.88%** | **21.66%** | **4.37%** | **3.73%** | **3.02%** | **2.62%** |

On SQL definitions the old modes lost even to the length rules.
The new examples made a substantial difference. On SQL answers,
Fast outperformed Balanced. On the translations, the two revisions
were nearly tied with their originals.

| PAWS-X | Texts | Bytes ÷ 4 | Characters ÷ 4 | Revised Fast | Revised Balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| German | 1,901 | 12.93% | 13.08% | 5.39% | 4.67% |
| English | 1,746 | 16.18% | 16.16% | 4.42% | 3.59% |
| Spanish | 1,927 | 14.06% | 14.27% | 5.18% | 4.22% |
| French | 1,927 | 13.45% | 14.11% | 4.93% | 4.08% |
| Japanese | 1,944 | 16.41% | 62.71% | 4.50% | 4.05% |
| Korean | 1,968 | 17.94% | 53.95% | 4.55% | 4.10% |
| Chinese | 1,908 | 19.93% | 64.58% | 5.10% | 4.89% |

Fast exceeded 5% on three languages. Balanced stayed below it on
average in each language, although two tokenizer families crossed
5% on the combined translations. Results on one translation benchmark
cannot establish accuracy for a whole language.

## How often is one estimate close?

| Test | Bytes ÷ 4 | Characters ÷ 4 | Revised Fast | Revised Balanced |
| --- | ---: | ---: | ---: | ---: |
| Within one token below 20 | 40.1% | 39.3% | 89.9% | 92.4% |
| Within 5% from 20 tokens | 17.1% | 13.0% | 73.5% | 76.8% |
| Within 5% at 100–499 tokens | 7.7% | 7.7% | 96.7% | 98.0% |
| 99th percentile absolute error from 20 tokens | 48.1% | 76.2% | 16.7% | 15.0% |
| Undercount over 10% from 20 tokens | 38.7% | 51.3% | 2.6% | 3.0% |

There were 328,011 comparisons below 20 tokens and 476,506 at or above
20. In the latter group, Balanced's worst relative miss was 42.4%.
It undercounted by over 10% a little more often than Fast. Use exact
accounting for a strict limit. Only 157 comparisons reached 2,000
tokens here. The [long-context tests](transfer.md) cover larger prompts.

The revision reduced error by 1.35 percentage points for Fast and 1.11
for Balanced. Paired 95% bootstrap intervals for those improvements
were [1.33, 1.38] and [1.08, 1.13] percentage points. We resampled
13,397 source rows within their datasets 2,000 times. We kept fields,
translations and all family results for a row together. These intervals
describe variation within this mix. They omit model and dataset shifts.

## Earlier workloads

| Validation | Original Fast | Revised Fast | Original Balanced | Revised Balanced |
| --- | ---: | ---: | ---: | ---: |
| [SQL and science](queries.md) | 6.55% | 4.07% | 5.28% | 3.55% |
| [Technical](practical.md) | 3.68% | 3.66% | 2.77% | 2.76% |
| [Mixed](transfer.md) | 3.02% | 2.99% | 2.09% | 2.08% |
| [Commands and formatting](commands.md) | 3.51% | 3.54% | 2.79% | 2.82% |
| Near 8k tokens | 3.18% | 3.17% | 1.50% | 1.50% |
| Near 128k tokens | 3.03% | 2.94% | 1.30% | 1.29% |

The two long sets cover four families. The other four sets cover
nineteen. The largest validation gain is in the set that motivated
the calibration. Commands and formatting regressed slightly in both
modes. As always, compare within a row.

## How fast on these short texts?

These measurements use an Apple M5 Max with a ready Rust estimator
and a borrowed UTF-8 string. Each process makes five passes of timed
batches per method. We take the median across three processes and
then the median across families. For speed we divide each family's
regular time by the other time before taking the median. **Higher
speed ratios are better. Lower error, time and energy are better.**
One CPU joule per million calls equals one microjoule per call.
The [energy reading](energy.md) covers CPU work attributed to the
process. It excludes other system energy.

| Rust method | Weighted error | ns per text | CPU J per million | Speed vs regular | Slowest family speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 16.88% | ~0.68 | ~0.0047 | ~1,847× | ~1,491× |
| Unicode scalars ÷ 4 | 21.66% | 15.6 | 0.106 | 80.2× | 65.7× |
| Three-byte stride | 5.99% | 31.7 | 0.233 | 39.4× | 31.3× |
| Direct | 5.23% | 38.6 | 0.287 | 32.5× | 26.0× |
| V2 Fast | 6.23% | 41.4 | 0.301 | 30.1× | 24.2× |
| Original Fast | 4.37% | 61.0 | 0.453 | 20.5× | 16.2× |
| **Revised Fast** | **3.02%** | **60.7** | **0.451** | **20.6×** | **16.7×** |
| Revised Fast with larger budget | 2.97% | 62.3 | 0.464 | 19.8× | 16.3× |
| V2 Balanced | 5.46% | 68.1 | 0.503 | 18.3× | 14.7× |
| Five bytes of context | 3.10% | 68.4 | 0.502 | 18.2× | 14.9× |
| Switch at 96 bytes | 2.87% | 74.2 | 0.540 | 16.8× | 13.5× |
| **Switch at 128 bytes** | **2.83%** | **78.6** | **0.569** | **15.9×** | **12.8×** |
| Four-byte blocks | 2.91% | 82.4 | 0.592 | 15.0× | 12.1× |
| **Revised Balanced** | **2.62%** | **115.3** | **0.817** | **10.8×** | **8.8×** |
| Original Balanced | 3.73% | 122.0 | 0.913 | 10.3× | 8.2× |
| Regular Tocolo | 0% | 1,247 | 7.578 | 1.00× | 1.00× |
| Sampled Tocolo | 0% | 1,274 | 7.568 | 0.98× | 0.93× |

Known length costs about as little as the measurement loop itself.
Fast took about 90 times as long as that rule and 3.9 times as long
as counting Unicode scalars and dividing by four. Relative to regular
Tocolo, Fast used about 1/17 as much CPU energy and Balanced about
1/9.3. Regular and sampled Tocolo did the same counting on this data.
[Longer texts](transfer.md) let the reference start sampling.

Fast cleared a 10× speedup in all 19 families. Balanced cleared it
in 17. The [length switch](stencil.md) uses Balanced through the cutoff
and again at 8 KiB and above. In between it uses the Fast pair rule with
the larger budget. Switching at 128 bytes saved about 37 ns per text
compared with Balanced and cost 0.21 percentage points of accuracy.
It cleared 10× on both time and CPU energy in every family here.
It remains an internal experiment. The Direct and stride rows use the
older fits. See the [controlled refits](lean.md) for a six-family study.

The two speedups below 10× for Balanced occurred on cl100k (9.27×)
and Gemma 4 (8.76×). The smaller changes in method ranking across
families are easy to miss in a median.

## What the caller pays

These rows use **one** target, o200k, on those same 42,343 texts. The
[experimental adapters](bridge.md) return the count as a number. They
gave the exact same estimates as Rust for every text. Python uses the
interpreter's cached UTF-8 representation on reused strings. Its bytes
path checks UTF-8. The Node string path includes encoding and copying
to WebAssembly. The resident case starts with valid bytes already in
Wasm memory. These are warm calls using CPython 3.13.1 and Node 22.17.0.

| o200k implementation | Error | ns per text | CPU J per million |
| --- | ---: | ---: | ---: |
| Python characters ÷ 4 | 22.02% | 25.5 | 0.200 |
| Python Fast | 2.97% | 98.6 | 0.753 |
| Python Balanced | 2.62% | 157 | 1.137 |
| Python Fast, checked bytes | 2.97% | 120 | 0.875 |
| Python Balanced, checked bytes | 2.62% | 177 | 1.261 |
| Python [ToCount 0.5](https://github.com/openscilab/tocount/tree/v0.5), English | 15.32% | 316 | 2.515 |
| Python ToCount, all languages | 20.64% | 321 | 2.553 |
| Python ToCount, default | 23.99% | 24,073 | 172.71 |
| Python [ZLogic token-calibrator](https://github.com/zlogic-labs/token-calibrator/tree/ef0e5485c27ec050e6b6f0111d44ddd74df1bed7), GPT-4o | 10.71% | 24,053 | 151.06 |
| Node UTF-16 length ÷ 4 | 22.02% | 3.46 | 0.030 |
| Node Fast, string | 2.97% | 202 | 1.514 |
| Node Balanced, string | 2.62% | 270 | 1.927 |
| Node Fast, resident | 2.97% | 108 | 0.817 |
| Node Balanced, resident | 2.62% | 179 | 1.217 |
| Node [TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1) | 6.98% | 4,373 | 32.87 |
| Rust Fast | 2.97% | 60.0 | 0.455 |
| Rust Balanced | 2.62% | 114 | 0.824 |
| Rust regular Tocolo | 0% | 1,150 | 7.130 |
| Rust sampled Tocolo | 0% | 1,169 | 7.276 |

Python Fast took 3.9 times as long as the character rule and used
3.8 times as much CPU energy. The character rule can use a stored
length here. Even including the binding cost, Python Balanced took
about half the time of the English ToCount preset. The default
ToCount estimator is general. Its English and all-language linear
fits target o200k.

In Node, TokenX took 16.2 times as long and used 17.1 times as much
CPU energy as Balanced with the string adapter. Balanced was closer
on 25,812 texts, TokenX on 6,750 and they tied on 9,781. Those wins
are worth keeping in mind when choosing an estimate for a different
mix. On [long contexts](staged.md) copying the text into Wasm can
dominate the total.

### Kimi

[TokenEstimate](https://github.com/infinigence/tokenestimate/tree/v0.1.0)
has a Kimi K2 preset. We used the same Kimi K2.6 reference for
everyone in this table. The Go 1.27.4 program uses the library
directly. The Rust rows start from a borrowed UTF-8 string.

| Kimi implementation | Error | ns per text | CPU J per million |
| --- | ---: | ---: | ---: |
| Go bytes ÷ 4 | 17.05% | 1.00 | 0.0084 |
| Go TokenEstimate 0.1.0 | 12.90% | 655 | 4.066 |
| Go TokenEstimate, sampled | 12.93% | 564 | 3.697 |
| Rust Fast | 2.98% | 60.7 | 0.448 |
| Rust Balanced | 2.55% | 117 | 0.810 |
| Rust regular Tocolo | 0% | 1,294 | 7.578 |
| Rust sampled Tocolo | 0% | 1,310 | 7.733 |

Balanced was closer on 31,120 inputs, the standard TokenEstimate preset
on 4,440 and they tied on 6,783. This measures the selected presets.
Other calibration choices and other workloads can change the gaps.
The [same-runtime comparison](kimi.md) also measures Light from Go,
including validation, allocations and reuse of an immutable string.

[Full results](field.json) · [Reproduction](../lab/README.md#training-with-titles-and-table-definitions) · [Run the preview](preview.md)
