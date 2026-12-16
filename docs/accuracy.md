# Accuracy of raw-text estimates

Balanced mode had **5.22% token-weighted absolute error** on 6,082
independent texts across 19 exact local tokenizer references. Of the
83,182 text/profile pairs with at least 20 reference tokens,
3.27% missed by more than 20%. A single count can be
much less accurate than the aggregate suggests.

Each comparison uses the same input for every mode and every profile. Lower
is better. WAPE is the sum of absolute count errors divided by the total
reference tokens across all indicated text/profile pairs. There is no cancellation
of overcounts and undercounts. Longer documents and tokenizers that use more
tokens carry more weight. The last column rounds the Unicode scalar count up
after division by four.

## By input type

| Input | Texts | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Multilingual set** | 6,082 | 10.40% | 6.94% | 5.22% | 5.03% | 36.16% |
| MT-Bench turns | 160 | 15.34% | 6.02% | 5.59% | 5.59% | 23.77% |
| HumanEval Python prompts | 164 | 14.51% | 6.06% | 3.05% | 3.03% | 17.80% |
| XQuAD passages | 2,880 | 10.14% | 6.79% | 4.96% | 4.75% | 36.67% |
| XQuAD questions | 2,878 | 11.78% | 9.32% | 9.30% | 9.30% | 37.43% |
| **Dolly English total** | 29,748 | 13.44% | 7.38% | 5.66% | 5.23% | 17.33% |
| All requests | 14,824 | 14.01% | 7.60% | 5.63% | 5.06% | 16.08% |
| Requests without context | 10,374 | 12.57% | 8.09% | 8.17% | 8.05% | 17.89% |
| Requests with context | 4,450 | 14.22% | 7.53% | 5.26% | 4.63% | 15.82% |
| Replies | 14,924 | 12.75% | 7.11% | 5.69% | 5.45% | 18.83% |
| **Long technical total** | 268 | 12.30% | 6.78% | 3.97% | 1.85% | 14.52% |
| Rust | 199 | 11.22% | 7.07% | 4.18% | 1.98% | 7.55% |
| Markdown | 21 | 10.22% | 6.91% | 4.66% | 2.64% | 14.90% |
| Mixed sections | 48 | 14.00% | 6.39% | 3.59% | 1.57% | 23.46% |
| Validation | 1,016 | 14.50% | 8.08% | 5.77% | 5.10% | 25.12% |

The multilingual set includes translations of the same passages. The long
set includes 48 mixed documents built from sections of that set's code and
Markdown plus generated JSON. The Dolly request row combines the two context
subgroups. A reply can refer to one of those requests. Rows are correlated.
These distributions are not a representative sample of production traffic.
The 1,016 validation texts were inspected during development. They include
seven trivial overlaps with earlier data, such as whitespace and single characters. The three evaluation
sets have no exact string matches with one another, development or validation.

## Individual estimates

The middle columns report absolute percentage error for pairs with at least
20 reference tokens. For shorter inputs the last column shows the mean absolute
error in **tokens**, including zero-token references. Signed bias divides total
signed error by total reference tokens. A negative bias indicates undercounting.

| Set and mode | Bias | Median | 90th percentile | 99th percentile | Short MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| external · tiny | +3.05% | 8.57% | 25.17% | 51.27% | 2.20 |
| external · fast | -0.04% | 5.93% | 17.26% | 30.74% | 1.73 |
| external · balanced | -0.10% | 4.74% | 14.29% | 26.43% | 1.73 |
| external · full | -0.22% | 4.65% | 14.29% | 26.09% | 1.73 |
| external · chars4 | -32.09% | 26.34% | 69.45% | 76.05% | 3.30 |
| english · tiny | +8.25% | 10.42% | 27.85% | 51.85% | 1.46 |
| english · fast | +2.73% | 5.88% | 15.79% | 28.57% | 1.02 |
| english · balanced | +3.07% | 4.98% | 13.79% | 27.27% | 1.02 |
| english · full | +2.99% | 4.88% | 13.64% | 27.27% | 1.02 |
| english · chars4 | +12.53% | 15.79% | 34.38% | 52.00% | 2.02 |
| long · tiny | -3.59% | 9.77% | 22.37% | 34.49% | — |
| long · fast | +0.00% | 5.52% | 13.96% | 26.75% | — |
| long · balanced | -0.47% | 3.06% | 7.85% | 12.04% | — |
| long · full | -0.40% | 1.73% | 4.30% | 7.96% | — |
| long · chars4 | -12.54% | 7.41% | 27.02% | 45.98% | — |

## By calibration reference

This table uses the 6,082 independent texts. Each family uses its [listed
representative](models.md). Only the 19 exact local references appear in the
main results. The last seven measure agreement with another estimator. They
cannot establish accuracy against a hosted provider. A shortcut or neighboring
model can also tokenize differently.

| Profile | Reference | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `o200k` | exact | 10.43% | 7.90% | 6.22% | 6.06% | 23.30% |
| `cl100k` | exact | 6.51% | 4.62% | 3.46% | 3.37% | 54.33% |
| `gemma4` | exact | 13.12% | 8.64% | 6.16% | 5.87% | 21.30% |
| `llama3` | exact | 13.41% | 7.67% | 6.10% | 5.90% | 29.37% |
| `llama4` | exact | 11.03% | 8.14% | 6.52% | 6.35% | 21.24% |
| `qwen3` | exact | 10.38% | 6.86% | 4.89% | 4.68% | 44.04% |
| `qwen3.5` | exact | 13.10% | 9.05% | 6.37% | 6.19% | 21.49% |
| `qwen4` | exact | 13.38% | 8.99% | 6.36% | 6.16% | 21.49% |
| `deepseek` | exact | 10.18% | 6.79% | 5.18% | 5.04% | 32.88% |
| `mistral-legacy` | exact | 7.25% | 4.03% | 2.64% | 2.42% | 58.02% |
| `mistral` | exact | 11.65% | 8.06% | 5.89% | 5.65% | 27.15% |
| `kimi` | exact | 8.08% | 6.05% | 4.67% | 4.54% | 43.14% |
| `glm5` | exact | 8.90% | 6.18% | 4.84% | 4.68% | 40.30% |
| `minimax` | exact | 9.90% | 5.67% | 4.34% | 4.21% | 44.91% |
| `command-a` | exact | 13.48% | 7.69% | 5.65% | 5.38% | 36.77% |
| `command-a-plus` | exact | 13.02% | 9.45% | 7.39% | 7.13% | 20.20% |
| `mistral-large` | exact | 11.14% | 8.26% | 6.79% | 6.68% | 26.30% |
| `glm4` | exact | 9.20% | 6.31% | 5.07% | 4.91% | 41.78% |
| `mistral-small-3.1` | exact | 10.64% | 7.26% | 5.13% | 4.80% | 32.15% |
| `claude-legacy` | estimate | 8.06% | 5.31% | 4.28% | 4.16% | 49.37% |
| `claude-modern` | estimate | 7.91% | 5.01% | 3.85% | 3.72% | 53.90% |
| `gemma3` | estimate | 13.03% | 8.65% | 6.16% | 5.87% | 21.30% |
| `gemini4` | estimate | 12.67% | 8.74% | 6.22% | 5.97% | 21.49% |
| `grok` | estimate | 10.41% | 7.90% | 6.22% | 6.06% | 23.30% |
| `grok-early` | estimate | 10.60% | 7.90% | 6.29% | 6.13% | 23.75% |
| `gemma2` | estimate | 12.45% | 8.12% | 5.80% | 5.62% | 25.52% |

## Scope and reproducibility

The independent sources are [XQuAD](https://github.com/google-deepmind/xquad),
[MT-Bench](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge/data/mt_bench)
and [HumanEval](https://github.com/openai/human-eval). All text was treated as
data. No benchmark code was executed. XQuAD contributes one question per
passage, across 12 languages, before removing duplicates. HumanEval contributes
only its prompt field. Chat turns exclude request framing.

The later [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
check uses English instructions followed by two newlines and their context
when present. Responses are separate texts. We removed exact duplicates,
including matches with the earlier sets. None of these data were used to
choose scoring rules. Only aggregate statistics are distributed.

All four modes are approximate. Short phrases, specialist vocabulary,
classical writing, unusual whitespace, encoded payloads, highly periodic
documents and isolated dense regions can cause large errors. No reported
percentile is a guarantee or a safe margin for a strict limit.

See [the complete metrics](accuracy.tsv), [data fingerprints](datasets.json),
[TokenX comparison](tokenx.md), [timings](benchmarks.md) and
[reproduction steps](../lab/README.md). Fractions in the TSV are unscaled. `NA` means
no reference counts met the condition for that metric.
