# Comparing hosted token counts on common inputs

## Fifteen inferred text mappings

YFarmX AI Fingerprinting measured the same 50 short diagnostic strings across hosted routes. We compared each target with a hosted control for which Lexcount has a pinned tokenizer or SDK reference. The table counts matching published token counts on probes with clean measurements for both routes. The report records both measurement dates, the exact comparison URL and a SHA-256 digest of the reviewed pairs. Dates matter for hosted aliases. [Source and methodology](https://yfarmx.com/ai/llms/model-fingerprints/) · [Attributed results for every ID](../evidence/hosted-comparisons.json)

| Target IDs | Hosted control | Matches per target |
| --- | --- | ---: |
| qwen3.7-max, qwen3.7-flash, qwen3.6-flash, qwen3.6-plus | Qwen3.5-35B-A3B | 50/50 |
| qwen-plus | Qwen3-8B | 50/50 |
| qwen3.8-omni-flash | Qwen3.8-2.4T-A95B | 47/49 |
| qwen3-coder-flash | Qwen3-Coder-30B-A3B-Instruct | 50/50 |
| sonar, sonar-pro | Llama 3.3 70B Instruct | 50/50 |
| glm-5-turbo | GLM-5 | 50/50 |
| glm-5v-turbo | GLM-4.5 | 50/50 |
| codestral-2508 | Mistral Large 2512 | 50/50 |
| gemini-2.5-flash-image, gemini-3.1-flash-lite-image | Gemini 2.5 Pro | 50/50 |
| gemini-3.1-flash-image | Gemini 2.5 Pro | 44/44 |

These are **hosted-to-hosted comparisons**. The shared signature supports trying the control's local tokenizer. It leaves the actual production vocabulary, token boundaries and performance on longer inputs uncertain. The three Gemini mappings use the Google SDK's local text reference for Gemini 2.5 Pro. The libraries continue to report estimate quality for all fifteen IDs. Gemini image-model measurements here cover only text. Separate measurements of prose, code and mixed inputs show variable request overhead even on routes with matching signatures. [Independent three-prompt comparison](proxy-coverage.md#comparisons-with-recorded-service-usage)

Grok 4.7 agreed with the GPT-4o control on 18/50 strings. Amazon Nova Pro and Qwen3.5-35B-A3B agreed on 11/50. Gemini 4 Argon agreed with Gemini 2.5 Pro on 28/50. Local replay subsequently supported a partial Gemma-family estimate for Argon and an emoji rule for Grok. [Direct local results](diagnostic-validation.md) [Grok comparison](https://yfarmx.com/api/model-compare?a=x-ai%2Fgrok-4.7&b=openai%2Fgpt-4o) · [Nova comparison](https://yfarmx.com/api/model-compare?a=amazon%2Fnova-pro-v1&b=qwen%2Fqwen3.5-35b-a3b) · [Gemini comparison](https://yfarmx.com/api/model-compare?a=google%2Fgemini-4-argon&b=google%2Fgemini-2.5-pro)

## Independent local replay across twelve routes

A second archive publishes the full strings and the measured change in request tokens after appending each string to a fixed prefix. This lets the native library compute the same difference locally without fitting request overhead. The 24 probes cover code, symbols, whitespace, accented text, CJK, Thai, emoji and numbers. The archive lacks a few valid counts on the two GPT routes. [Pinned source](https://github.com/majiayu000/stealthprint/tree/f0fad719bf9707ccc3706683bfd4143d108011c0) · [Results by probe](../evidence/differential-results.json)

| Model | Local raw-text deltas matching recorded deltas | Largest error in tokens |
| --- | ---: | ---: |
| Claude Haiku 5.5, DeepSeek V4 Pro, GLM-5.3, Kimi K3.1 Pro, MiniMax M3.1 Flash | 24/24 each | 0 |
| GPT-5.6 Luna | 23/23 | 0 |
| GPT-6 Luna | 21/21 | 0 |
| Grok 4.7 | 10/24 | 5 |
| Gemini 4 Argon | 12/24 | 7 |
| Qwen3.7-Plus, Qwen3.8-Flash, Qwen3.8-Max | 0/24 each | 4 |

On all three Qwen routes, 23 raw deltas were one token below the recorded value. The whitespace-only delta was four tokens above it. Removing trailing whitespace from each complete message, including the prefix-only control, reproduced all 24 deltas for each route. This secondary calculation was chosen after seeing the discrepancies. It suggests trimming on the recorded route and needs independent confirmation elsewhere. The default library operation preserves the caller's bytes. [Scoring code](../../scripts/eval/score_differential.py)

## Reproduce

The first command downloads published comparison records. Repeating it without the fetch flag checks the saved records offline. The second evaluation reads immutable Git objects and calls the local library. It requires the provisioned tokenizer cache and the shared library path described in the [evaluation instructions](proxy-coverage.md#reproduce-locally).

```sh
python3 scripts/eval/verify_hosted_comparisons.py --sources sources/hosted --fetch
python3 scripts/eval/verify_hosted_comparisons.py --sources sources/hosted
git clone https://github.com/majiayu000/stealthprint sources/stealthprint
python3 scripts/eval/score_differential.py --archive sources/stealthprint --cache tokenizers --output differential.json
```

## Grok 4.20 and 4.3 request accounting

Cloudflare publishes four complete, non-streaming request examples with identical payloads across three xAI routes after removing the model name. In page order, the reported input totals are 130, 145, 190 and 135 for grok-4.20-0309-non-reasoning. The reasoning variant adds two to each total and Grok 4.3 adds eight. Thus all three agree on the changes between these requests. Their absolute service totals include substantial framing, and four English requests leave the raw tokenizer unresolved. The multi-agent Responses route is separate. Its first example alone reports 11,014 input tokens for a short question. All four identifiers retain the generic raw-text estimate. [Non-reasoning receipts](https://developers.cloudflare.com/ai/models/xai/grok-4.20-0309-non-reasoning/) · [Reasoning receipts](https://developers.cloudflare.com/ai/models/xai/grok-4.20-0309-reasoning/) · [Grok 4.3 receipts](https://developers.cloudflare.com/ai/models/xai/grok-4.3/) · [Multi-agent receipts](https://developers.cloudflare.com/ai/models/xai/grok-4.20-multi-agent-0309/)

## Single-user prompts on Amazon Nova and Grok 4.5

A July OpenRouter study published the exact request runner and usage receipts. Fifteen prompts had positive output on Nova Pro v1, Nova Premier v1 and Grok 4.5. We scored changes in input usage for all 105 unordered pairs from those 15 prompts. These pairs reuse inputs. They measure how well the local counter predicts a change to the user’s text under that route’s request processing. [Recorded requests](https://github.com/victorsalmon/LLM-bench-data/blob/c6bc03ff1965782a87e73797431ce9c40ade29e9/data/output-experiment/session6-output-verbosity.csv) · [Original prompt construction](https://github.com/victorsalmon/LLM-bench-data/blob/c6bc03ff1965782a87e73797431ce9c40ade29e9/scripts/run-output-experiment.ps1)

| Model | Matched changes, local | Matched changes, generic | Sum of absolute errors, local / generic |
| --- | ---: | ---: | ---: |
| Amazon Nova Pro v1 | 21/105 | 15/105 | 166 / 180 |
| Grok 4.5 | 66/105 | 66/105 | 54 / 54 |

The choice of reference prompt matters. Relative to the first prompt alone, Nova matched 0/14 changes and the generic counter matched 2/14. Nova Premier’s recorded totals exceeded Pro’s by 34 on 13 prompts, 35 on one and 36 on another. Treat these as route-specific receipt comparisons. Replay with `python scripts/eval/score_session6.py --sources ./sources/session6 --cache ./tokenizers --fetch --output ./session6-results.json` after setting `LEXCOUNT_LIBRARY`. [Counts and scoring](../evidence/session6-results.json)
