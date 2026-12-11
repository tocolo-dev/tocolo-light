# Token counts on shared application prompts

OpenRouter’s October 2026 benchmark retained 1,800 selected responses to 60 fixed tasks on ten routes. Each route received each prompt three times with the same system instruction. The tasks cover invoice tables, date calculations, information extraction, Python, constrained writing and refunds. Six of the ten Lexcount identifiers belong to the original 152-model cohort. This study uses the published historical results and runs locally. [Publisher’s study and companion download](https://openrouter.ai/blog/tutorials/how-to-benchmark-llms/) · [Complete predictions and observed totals](../evidence/openrouter-task-results.json)

Raw text counts omit request framing. For each counter and route, we summed its local counts for the system and user text and fitted one additive offset using the publisher’s 40 baseline tasks. The offset is the lower median residual across distinct prompts, taking the median of each prompt’s three recorded totals first. We froze those offsets and tested the publisher’s other 20 tasks. A prompt earns an exact match only if the prediction matches **all three** recorded input totals. The largest error is measured over the 60 held-out responses per route. The generic counter gets its own offset under the same procedure. None of the fitted offsets is part of the runtime.

| Archived route | Generic exact prompts, out of 20 | Lexcount exact prompts, out of 20 | Largest Lexcount error, tokens |
| --- | ---: | ---: | ---: |
| Claude Haiku 5.5 | 0 | 20 | 0 |
| Claude Sonnet 5.5 | 0 | 20 | 0 |
| GPT-6 Luna | 20 | 20 | 0 |
| GPT-6.1 Sol | 20 | 20 | 0 |
| Gemini 3.8 Flash | 0 | 16 | 1 |
| DeepSeek V4.1 Flash | 1 | 20 | 0 |
| Grok 4.7 | 4 | 4 | 203 |
| MiMo V2.6 Flash | 3 | 20 | 0 |
| Mistral Large 4.0 | 2 | 20 | 0 |
| GLM-5.3 | 3 | 20 | 0 |

For MiMo, the input totals vary between repeats on two baseline tasks. For Mistral, they vary on one. The scorer retains every selected response regardless of its grade, provider or agreement with the others. It verifies the publisher’s archive and task checksums, the returned model IDs, unique generation IDs and the complete model/task/repeat matrix. The JSON report records provider counts, snapshot IDs, task IDs and each held-out observation. Repeated calls and similarly generated invoice rows are correlated. These scores describe this workload. [Scorer](../../scripts/eval/score_openrouter_tasks.py)

The archived DeepSeek route names the V4.1 Flash checkpoint. Its original tokenizer has Git blob ID `6a15814dd25c934028034531da744c689f87ff21`, identical to the tokenizer used by Lexcount’s `deepseek-flash` mapping. The archive identifies Xiaomi’s Flash RL checkpoint as the source for the MiMo route. [DeepSeek checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) · [Pinned Lexcount artifacts](../../data/artifacts.json)

## Grok 4.7 on invoice tables

The four held-out 200-row invoices each cost **203 more tokens** than the calibrated Grok estimate predicted. All tested rows contain a comma immediately followed by a Boolean value. An exploratory counter that separates the comma from that value reduced total absolute error across the 60 held-out Grok responses from 2,508 to 108. Adding one token per invoice row gave exactly the same predictions across **all 60 distinct tasks**, including the calibration set. These observations establish a repeatable error on that table format. Identifying a token boundary requires independent examples where the two features vary separately. The shipped Grok profile retains its existing segmentation. [Candidate and control predictions](../evidence/openrouter-task-results.json)

## Replay

Download the publisher’s companion ZIP from the study and keep it intact. Build the release library, set `LEXCOUNT_LIBRARY` to its absolute path and provision the tokenizers for `gemini-3.8-flash`, `deepseek-flash`, `mimo-v2.6-flash`, `mistral-large-4` and `glm-5.3` with the fetch script. Run the comparison using Python 3.11 or later. The scorer reads the JSON stored in the ZIP and requires no hosted credentials or inference calls.

```sh
python scripts/eval/score_openrouter_tasks.py --archive benchmark-reader-companion.zip --cache ./tokenizers --output results.json
```

## Grok 4.7 stream boundaries

Vals AI publishes Grok 4.7 programming trajectories with character offsets for streamed reasoning and assistant text. We checked all 193 tasks against the publisher’s digests and assigned whole tasks to training or testing by hashing the task ID. On 134 training tasks we looked for strings that ordinary o200k encodes as a single token but Grok regularly split between stream events. The search covered ASCII pretokenizer pieces of 2–32 characters. A candidate needed at least ten observations of the same internal split, that split in at least 80% of occurrences, and an internal split on at least three tasks. We accepted only channels whose event offsets covered the full string without gaps. [Vals AI trajectory browser](https://www.vals.ai/benchmarks/programbench/trajectories?model=grok-grok-4-7) · [Reproducible scorer](../../scripts/eval/score_grok_stream_boundaries.py)

This produced **246 candidate pieces**. On the other 59 tasks the same internal boundaries appeared in **13,598 of 14,140 occurrences** (96.2%). We then added one token per inferred boundary to the existing local count and tested the result against *input* counts from three independent sources. Each counter received the same calibration and evaluation procedure. [Counts, splits and offsets](../evidence/grok-stream-boundaries.json)

| Input workload | Shipped exact | Candidate exact | Shipped total absolute error | Candidate total absolute error |
| --- | ---: | ---: | ---: | ---: |
| 20 held-out OpenRouter tasks, three receipts per task | 4/20 | 4/20 | 2,508 | 2,508 |
| 14 held-out Tokenwaster requests | 1/14 | 0/14 | 1,257 | 1,242 |
| 50 YFarmX diagnostic strings | 26/50 | 26/50 | 95 | 95 |

The candidate reproduced a feature of streamed output. It gave mixed results on input counts, including the same 203-token maximum miss on the invoice tasks. Generated tokens can be segmented differently when the finished string is encoded as input, and transport can combine multiple tokens in one event. The shipped Grok 4.7 estimate retains its existing rules. [Tokenwaster input study](proxy-coverage.md) · [Diagnostic methodology](diagnostic-validation.md)

To replay, use the public OpenRouter companion ZIP described above and set `LEXCOUNT_LIBRARY` to the built library. The first run downloads the public trajectory index, recordings and diagnostic references. Repeat without `--fetch` to use the cache.

```sh
python scripts/eval/score_grok_stream_boundaries.py --sources ./programbench --traces ./traces \
  --diagnostics ./diagnostics --archive benchmark-reader-companion.zip --fetch --output ./grok-streams.json
```
