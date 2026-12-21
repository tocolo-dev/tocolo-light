# TokenX and Tocolo Light

We compared [TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1)
with the npm build of Tocolo Light. Both received the same JavaScript strings.
We used TokenX defaults and Light's `o200k` profile. All references are raw-text
`o200k_base` counts. All four Light modes also matched the Rust results on every
validation, multilingual, English and long technical input.

See [processing costs on the same inputs](tocolo.md) for TokenX, all four
Light modes and regular and sampled Tocolo in Node.js.

## Token-weighted error

Lower is better. WAPE sums absolute count errors and divides by the sum of
reference tokens. Characters / 4 rounds up and uses Unicode scalar values.

| Texts | N | TokenX | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TokenX benchmark | 9 | 3.50% | 6.69% | 3.96% | 5.48% | 3.60% | 39.83% |
| TokenX holdout | 3 | 7.54% | 10.31% | 8.30% | 3.24% | 3.02% | 3.44% |
| Validation | 1,016 | 9.38% | 13.61% | 7.66% | 5.50% | 4.91% | 23.52% |
| Multilingual | 6,082 | 21.11% | 10.43% | 7.90% | 6.22% | 6.06% | 23.30% |
| Dolly English | 29,748 | 6.14% | 11.66% | 6.77% | 5.38% | 4.98% | 18.80% |
| Long technical | 268 | 3.47% | 10.85% | 6.30% | 3.71% | 2.06% | 9.43% |

The 6,082-text independent benchmark is dominated by translated passages
and questions. In English the gap is smaller. On long technical material,
TokenX has a slight advantage over balanced by total absolute error, while
full has the lowest error here. These results do not rank the libraries on
unmeasured inputs or compare capabilities such as splitting text.

| Independent subset | N | TokenX | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MT-Bench turns | 160 | 5.92% | 14.57% | 5.46% | 5.19% | 5.32% | 24.37% |
| HumanEval prompts | 164 | 6.59% | 14.24% | 6.21% | 3.05% | 3.04% | 15.33% |
| XQuAD · ar | 480 | 36.38% | 8.14% | 7.38% | 6.07% | 5.78% | 21.25% |
| XQuAD · de | 480 | 6.33% | 10.72% | 6.96% | 5.23% | 5.02% | 10.19% |
| XQuAD · el | 480 | 8.81% | 7.51% | 7.59% | 6.76% | 6.66% | 31.33% |
| XQuAD · en | 478 | 6.26% | 12.23% | 7.35% | 5.88% | 5.53% | 22.33% |
| XQuAD · es | 480 | 6.05% | 10.69% | 7.33% | 5.61% | 5.67% | 12.52% |
| XQuAD · hi | 480 | 30.56% | 11.00% | 8.88% | 7.51% | 7.54% | 22.65% |
| XQuAD · ro | 480 | 24.53% | 10.59% | 6.90% | 5.58% | 5.55% | 12.80% |
| XQuAD · ru | 480 | 15.48% | 14.48% | 11.90% | 7.45% | 6.49% | 10.76% |
| XQuAD · th | 480 | 61.10% | 8.80% | 7.37% | 6.22% | 6.18% | 41.22% |
| XQuAD · tr | 480 | 23.41% | 8.54% | 8.01% | 6.76% | 6.86% | 12.01% |
| XQuAD · vi | 480 | 12.63% | 14.02% | 9.36% | 7.23% | 6.93% | 13.07% |
| XQuAD · zh | 480 | 9.40% | 8.43% | 6.38% | 4.83% | 4.81% | 67.03% |

## English prompts and responses

We scored [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
after freezing the estimators. A request is the instruction plus its optional
context separated by a blank line. Replies are separate strings. Exact duplicates
were removed. All rows use the same raw-text reference as above.

| Texts | N | TokenX | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All requests | 14,824 | 5.96% | 11.96% | 6.92% | 5.40% | 4.87% | 17.73% |
| Without context | 10,374 | 7.76% | 11.43% | 7.54% | 7.51% | 7.43% | 17.94% |
| With context | 4,450 | 5.70% | 12.03% | 6.83% | 5.10% | 4.50% | 17.70% |
| Replies | 14,924 | 6.35% | 11.30% | 6.59% | 5.36% | 5.11% | 20.09% |

The following table groups prompts and replies by **reference tokens**.
The two error columns give the mean absolute miss in tokens. The final
three columns count which estimator was closer per text. A tie includes
two different estimates equally far from the truth.

| Tokens | N | TokenX MAE | Balanced MAE | TokenX closer | Tied | Balanced closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Under 20 | 12,175 | 0.92 | 0.93 | 3,679 | 5,123 | 3,373 |
| 20–99 | 10,390 | 3.61 | 3.15 | 3,909 | 1,653 | 4,828 |
| 100–499 | 6,541 | 11.56 | 9.59 | 2,638 | 374 | 3,529 |
| 500+ | 642 | 49.27 | 46.37 | 311 | 8 | 323 |
| **All** | 29,748 | 5.24 | 4.59 | 10,537 | 7,158 | 12,053 |

TokenX has a small edge on English inputs shorter than 20 tokens. Balanced
has lower aggregate error across the entire English set. The [Node
benchmark](benchmarks.md) also measures both libraries on these same strings.

## Mean absolute percentage error

This gives every document with a positive reference count equal weight, matching
the metric in [TokenX's accuracy test](https://github.com/johannschopplich/tokenx/blob/v2.2.1/test/accuracy.test.ts).
A token or two on a very short question can be a large percentage.

| Texts | N positive | TokenX | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TokenX benchmark | 9 | 3.29% | 9.29% | 4.44% | 4.67% | 3.71% | 28.80% |
| TokenX holdout | 3 | 7.03% | 9.79% | 7.78% | 3.02% | 3.01% | 3.79% |
| Validation | 1,015 | 12.17% | 13.48% | 9.04% | 7.94% | 7.81% | 26.56% |
| Multilingual | 6,082 | 20.35% | 12.44% | 9.85% | 8.91% | 8.85% | 23.48% |
| Dolly English | 29,748 | 7.99% | 12.36% | 8.16% | 7.68% | 7.63% | 19.42% |
| Long technical | 268 | 3.95% | 10.55% | 6.37% | 3.57% | 2.22% | 7.99% |

## TokenX's own inputs

The first nine rows use [the tagged sample definitions](https://github.com/johannschopplich/tokenx/blob/v2.2.1/test/fixtures/samples.ts)
and the last three use [their separate holdout](https://github.com/johannschopplich/tokenx/blob/v2.2.1/test/holdout.test.ts).
The source example concatenates the three files without a delimiter. That
tagged source evaluates to 3,560 reference tokens, differing from the 3,496
in the [checked-in chart](https://github.com/johannschopplich/tokenx/blob/v2.2.1/docs/bench.md).
We counted the actual files. Both pinned Tocolo and independent `tiktoken`
returned 3,560. The remaining eight reference counts match the chart.

| Document | Reference | TokenX | Tiny | Fast | Balanced | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chat-transcript-en | 293 | 285 | 244 | 316 | 310 | 316 |
| github-releases-api | 8,075 | 8,551 | 7,807 | 8,374 | 8,633 | 8,397 |
| source | 3,560 | 3,398 | 4,200 | 3,598 | 3,753 | 3,576 |
| vite-plugin-api-en | 6,901 | 7,155 | 7,162 | 6,219 | 6,794 | 7,008 |
| cat-ja | 12,437 | 11,914 | 12,271 | 12,625 | 11,059 | 12,047 |
| cat-ko | 7,117 | 6,815 | 5,900 | 6,398 | 6,504 | 6,504 |
| cat-zh | 9,057 | 8,953 | 9,313 | 9,012 | 8,859 | 8,648 |
| great-gatsby-en | 4,391 | 4,479 | 4,765 | 4,552 | 4,403 | 4,513 |
| die-verwandlung-de | 4,437 | 4,384 | 4,972 | 4,513 | 4,428 | 4,460 |
| candide-fr | 5,172 | 4,718 | 4,741 | 4,532 | 4,838 | 4,937 |
| whitehouse-cookbook-en | 3,717 | 3,651 | 3,567 | 3,616 | 3,756 | 3,601 |
| library-ru | 5,015 | 4,486 | 5,868 | 5,428 | 4,937 | 5,084 |

TokenX's 12 inputs were kept out of fitting. Its sample set is useful for
reproducing its benchmark and its three holdouts are too small for a broad
claim. One validation source includes a different excerpt from the same
French work as one of these holdouts. Validation informed development.
We froze scoring before measuring the independent and long sets.

[All metrics and group sizes](tokenx.tsv) include a separate JavaScript
`length4` baseline that counts UTF-16 code units. See also
[CPU measurements](benchmarks.md), [other profiles and tail errors](accuracy.md)
and [reproduction steps](../lab/README.md).
