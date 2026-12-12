# Check Tocolo against provider usage

Use the [offline suite](../verification/README.md) on every change. Run [live probes](../scripts/validate_live.py) separately when you want new evidence about a hosted model. A tokenizer file can stay identical while a host changes its chat template, tool formatting or routing. The probes use fixed synthetic text. They never send application traffic or read prompts from your repository.

## Start with a plan

Run from the checkout with a current [Tocolo wheel](examples.md#python--nodejs--typescript) installed. A populated local cache gives the best estimates. Set `--cache` to your own tokenizer directory or use `target/verification/assets` after verification setup.

```sh
python3 scripts/validate_live.py --refresh --models auto \
  --cache target/verification/assets --budget-usd 0.25 \
  --budget-tokens 150000 --out target/live/plan.json
```

`--refresh` downloads the public [model list](https://openrouter.ai/docs/api/api-reference/models/get-models) and [embedding list](https://openrouter.ai/docs/api/api-reference/embeddings/list-embeddings-models). No credentials are needed. Omit it to plan offline from the saved snapshot. The report gives each remote ID, local ID, mapping source, probe, local method, token count, price projection and reserve. Check the exclusions before interpreting coverage.

## Select popular routes

```sh
python3 scripts/validate_live.py --models auto --refresh \
  --top-text 100 --top-embeddings 100 --include-free \
  --cache target/verification/assets --budget-usd 0.25 \
  --budget-tokens 150000 --out target/live/weekly-plan.json
```

Each `--top-*` option selects the first rows of its own weekly [text](https://openrouter.ai/api/v1/models?output_modalities=text&sort=top-weekly) or [embedding](https://openrouter.ai/api/v1/models?output_modalities=embeddings&sort=top-weekly) list **before** mapping and budgeting. A miss at rank 20 stays a miss. The planner never fills it with rank 101. Omit one option to select only the other list. The weekly snapshot is stored separately.

Read `weekly_rankings`, `skipped` and each probe's `weekly_rank` together. Count a route once across its probes. `model` is the wire ID, `local_model` selects the counter and `canonical` records the listed release. `shared_local_ids` lists multiple selected routes that use one counter ID. Distinct providers, prices, request formats and served revisions still need separate observations.

The library recognizes [reviewed gateway names](../data/openrouter_aliases.json) with the `openrouter/` prefix. The planner additionally checks live listing metadata for canonical slugs and published checkpoint IDs. It skips missing or changed reviewed slugs and checkpoints. Use `remote=local` only after reviewing the specific release. Never normalize dates, sizes or routing suffixes globally. `--include-free` allows explicitly listed zero-price `:free` variants in auto mode. These still reserve tokens. Batch, router and moving-alias rows stay out of synchronous tests.

### December 12, 2026 snapshot

| Weekly list | Matched routes | Distinct Tocolo IDs | What was counted |
| --- | ---: | ---: | --- |
| Text API, first 100 | 95 | 94 | First 20 all mapped, six opt-in free entries |
| [Public text index](https://openrouter.ai/for-ai/#models-text), first 100 | 88 | 87 | Eight moving aliases resolve to releases already in the list |
| Embedding API, all 48 | 33 | 33 | Five listings were batch variants |

The [public weekly index](https://openrouter.ai/for-ai/) ranks by tokens processed. On this date, excluding its eight moving names left the first 92 text API entries in the same order. One standard and free Nemotron 3.5 Super VL pair accounts for the duplicate local ID. The public index and the sorted API are separate denominators. Source [OpenRouter rankings](https://openrouter.ai/rankings), December 12, 2026.

Five text API entries remained outside the ranked plan. [Luna Pro](https://openrouter.ai/openai/gpt-6-luna-pro) changes the reasoning mode. Luna Batch needs a batch runner. ScaleDown Toolcall lacked a supported output cap. Gemini 3.1 Flash Lite Preview has a different version from the stable release. [Particle-1](https://openrouter.ai/particle-ai/particle-1) is post-trained on DeepSeek, which alone cannot establish a tokenizer or prompt frame.

The ranked command planned 256 requests for 128 routes, with 67,225 tokens and USD 0.0984 reserved. Of the 95 text routes, 41 had an exact local raw counter. Eight had an exact local request count for both smoke prompts. Only a receipt can show whether a specific host agrees.

## Plan across the catalog

The ordinary OpenRouter snapshot on the same day contained 466 chat listings and 43 embedding listings. With the full cache and no free variants, the smoke plan reached **235 distinct Tocolo IDs** across 34 vendor prefixes. That covered 202 of 417 local generation and reasoning IDs and 33 of 70 local embedding IDs. The full catalog of 558 IDs also includes speech models, a decision checkpoint and rerankers. Many entries are alternate names for one release. ID coverage is a different measure from the share of popular releases or traffic covered.

Of the 235 matches, 178 used routes, six canonical slugs, 35 named aliases and 16 checkpoint references. The planner excluded 99 unmapped listings, 137 variants or moving aliases, 18 unsupported modalities or endpoints, 14 search or routing models and five routes without an advertised output limit. One [preview route](https://openrouter.ai/api/v1/models/google/gemini-2.5-pro-preview/endpoints) pointed to a different release.

| Suite | Probes | Requests | Reserved tokens | Projected USD | Reserved USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `smoke` | English and multilingual code | 470 | 124,747 | 0.0310 | 0.2447 |
| `full` | Also multi-turn and a tool schema where supported | 872 | 317,805 | 0.1160 | 0.7011 |
| `extended` | Also Unicode whitespace and a longer JSON-lines sample where it fits | 1,336 | 707,094 | 0.3425 | 1.4603 |

These are local projections with a full tokenizer cache and room for every matched route in each plan. Each chat probe reserves one [output token](https://openrouter.ai/docs/api/reference/parameters), or 16 on the six routes that advertised only `max_completion_tokens`. Prices and availability change. The provider may reject small output limits, add hidden context or use a different tokenizer. A missing credential, gated route or rejected request yields no accuracy evidence.

## Keep spending small

This three-model dry run planned 16 calls in the same snapshot. It projected $0.0026 and reserved 8,365 tokens and $0.0110.

```sh
python3 scripts/validate_live.py --suite extended \
  --models openai/gpt-4o,amazon/ergo-1.0,openai/text-embedding-3-small \
  --cache target/verification/assets --budget-usd 0.05 \
  --out target/live/pilot-plan.json
```

- Pass `remote=local` when you have reviewed a mapping. Explicit selections must fit the whole budget. With `--models auto`, selection rotates through providers and keeps each model's probes together. Use `--shards 7 --shard 1` through `--shard 7` for stable partitions. Each run has its own budget.
- The USD projection uses the local request count and, conservatively, the highest listed rates across tiers even for short probes. The reserve allows the greater of twice the local tokens and the UTF-8 size of the serialized prompt, plus 128 tokens and the output allowance. A separate token reserve limits the plan. Both estimates can be wrong.
- OpenRouter execution requires a **dedicated, non-renewing, credit-limited API key**. Its total credit limit must be at most the chosen USD budget, with enough remaining for the plan. The key must include BYOK in its limit. Use a workspace with no external provider keys. The [current-key check](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key) reads the spending limit and remaining credits. See [key settings](https://openrouter.ai/docs/api/api-reference/api-keys/create-keys) and [credit limits](https://openrouter.ai/docs/api/reference/limits). Keep secrets in the environment, outside the repository and reports.
- After reviewing the pilot, set `OPENROUTER_API_KEY` and repeat the same command with `--execute --expect-plan target/live/pilot-plan.json` and a **new** `--out target/live/pilot.json`. Execution refreshes the public catalogs and rechecks the budget. The optional `--expect-plan` compares the selected routes, request bodies, local counts, price quotes and both budget limits before sending credentials. A change stops the run so you can review a fresh plan. The tool sends requests sequentially. Requests disable provider fallbacks and set [maximum provider prices](https://openrouter.ai/docs/guides/routing/provider-selection). Chat requests also require parameter support. The provider controls final charges. A local script cannot guarantee a hard billing cap.
- HTTP 400, 404 and 422 are recorded as rejections. Other HTTP failures, ambiguous results or a reservation overrun stop the run. There are no automatic retries. Check the partial receipt and provider account before repeating a failed request. [Chat usage](https://openrouter.ai/docs/guides/guides/usage-accounting) must include a cost. [Embedding responses](https://openrouter.ai/docs/api/api-reference/embeddings/create-embeddings) may omit cost, which is reported separately. `reported_cost_usd` only sums costs actually returned.

## Read and replay the evidence

Planning and replay require the stored local ID to resolve to itself. A removed snapshot that now resolves to its base model stops the comparison. For an older receipt, install the Tocolo version used to produce it before replaying it. A changed checkpoint or model name needs a new, separately reviewed plan.

```sh
python3 scripts/validate_live.py --replay target/live/pilot.json \
  --cache target/verification/assets --out target/live/recount.json
```

Replay needs no account or network. If a process was interrupted, keep its adjacent `.pending` file so completed observations can be recovered. An in-flight call is marked before sending and may have been billed even if no response survived. Replay returns a nonzero status on missing or failed observations. It validates the probe fingerprints and counts the same inputs with the installed library. The `absolute_error_change` summary compares the new and previous errors on exactly those observations. A successful replay can still show count differences. Install the rebuilt wheel before comparing revisions. The script saves usage and routing metadata, never a completion, embedding vector, API key or raw error body.

- **Request error** is local minus reported input tokens. Negative values are undercounts. Compare the same route, upstream, served revision and probe before calling a change a regression.
- **Raw delta error** compares how much two plain user inputs change the raw local count and hosted input usage. It is computed only for the same reported upstream and served model. Matching deltas with a consistent offset suggest looking at framing first. Context-dependent framing can also change a delta.
- Check `quality` and `method`. Both fields describe local behavior. Even a verified local chat template can differ from the one a gateway serves. Embeddings are checked as one item, without chat markup. A gateway observation is evidence for that route only.

### Detect changes at the provider

Save a separate receipt on each run. Once you have two, add `--baseline` to replay the newer one. This step is offline.

```sh
python3 scripts/validate_live.py --replay target/live/later.json \
  --baseline target/live/pilot.json --cache target/verification/assets \
  --out target/live/comparison.json
```

Read `hosted_comparison` alongside `absolute_error_change`. The first compares reported usage between runs. The second measures the effect of upgrading Tocolo on the newer receipt alone. A positive `hosted_input_change` means the provider reported more input tokens for that probe than before. The comparison skips changes in the catalog revision, reported upstream, served name, local mapping, probe input or output limit. Missing upstream labels and failed requests are listed separately. A stable name can still point to a new model revision. For direct count endpoints only the requested name is available.

## Examples from real recordings

The release suite replays 53 [ReqLLM recordings](https://hexdocs.pm/req_llm/fixture-testing.html) without calling a provider. The [source list](../verification/references.json) pins each file to a commit and a SHA-256 digest. The parser checks the original request bytes against the recorded JSON and validates reported usage. The 34 OpenRouter recordings cover 28 local IDs and eight upstream labels from December 2025 to October 2026. The 19 direct requests cover 11 IDs from May to September 2026. Both groups come from the same archive and some prompts repeat.

| Endpoint | Requests | Local totals equal to reported usage | Local minus reported tokens |
| --- | ---: | ---: | ---: |
| OpenRouter embeddings, one shared input | 22 | 20 | −2 to 0 |
| OpenRouter chat completions | 12 | 4 | −69 to +6 |
| OpenAI embeddings, including batched input | 4 | 4 | 0 |
| OpenAI Responses | 4 | 1 | −39 to +28 |
| Anthropic Messages | 6 | 1 | −168 to 0 |
| Google generateContent | 5 | 0 | −98 to +21 |

The raw text count matched five of the 22 routed embedding observations. Including the checkpoint’s single-sequence markers raised that to 20. The 17 with a pinned Hugging Face tokenizer all matched the default postprocessor. Thirteen added two tokens. Qwen3-Embedding 4B and 8B added one. Both Perplexity v1 checkpoints added none. The two remaining differences were Gemini Embedding 001 (one token low) and Mistral Embed (two low). Use the [per-input limits](multimodal.md#short-text-windows) to avoid reserving those positions twice. A single prompt cannot establish which postprocessor a host uses.

These are diagnostics on selected prompts. They do not establish an accuracy rate for a model, a gateway or the catalog. For example, two Gemma 4 checkpoints with verified local chat templates counted 16 tokens on the same user text. Their respective hosts reported 10 and 19. Pin the served ID and upstream when investigating an offset.

The offline `closed` lane also parses real recorded [Nova Pro](https://github.com/agentjido/req_llm/blob/cfae953f36c471f39cd9aee1038d3dce086ae973/test/support/fixtures/openrouter/amazon_nova_pro_v1/basic.json) and [Grok 4.3](https://github.com/agentjido/req_llm/blob/cfae953f36c471f39cd9aee1038d3dce086ae973/test/support/fixtures/openrouter/x_ai_grok_4_3/basic.json) usage. On the same visible three-token input, the recorded totals were 3 and 133. Local generic chat framing gave 10 on both. The Grok request included a reasoning setting. Two observations cannot establish a constant correction.

## Replay a larger public sample

With the current wheel, PyYAML, Hugging Face `tokenizers` and the verified cache installed, point the script at a local [ReqLLM checkout](https://github.com/agentjido/req_llm/tree/cfae953f36c471f39cd9aee1038d3dce086ae973/test/support/fixtures) at commit `cfae953f36c471f39cd9aee1038d3dce086ae973`.

```sh
python3 scripts/verification/public_usage.py /path/to/req_llm \
  --cache target/verification/assets --out target/live/public-usage.json
```

The [manifest](../verification/public-usage.json) selects recorded request bodies with attributable usage for supported endpoints. A digest binds the selected paths to the contents. The script checks 393 recordings, including 283 direct and 110 routed calls, with 348 distinct serialized bodies. The sample overlaps the release suite. Do not add their totals. Some models share an identical input. Tool prompts, system messages and structured responses account for many of the larger errors.

Use a fresh `--out` and pass the earlier file to `--baseline` to compare absolute errors on the same requests. Report improvements, regressions and unchanged rows separately. Hold out other inputs before fitting changes. The script works offline and never replays the prompts over a network.

## Direct provider checks

Select `--provider anthropic --models claude-sonnet-4-6` or `--provider gemini --models gemini-2.5-flash` instead of OpenRouter. The same dry-run and replay workflow uses the [Claude count endpoint](https://platform.claude.com/docs/en/build-with-claude/token-counting) or [Gemini count endpoint](https://ai.google.dev/gemini-api/docs/tokens). Live calls require `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` respectively. The zero generation-cost projection excludes provider quotas or other charges. Count endpoints and actual inference receipts answer different questions.

For ongoing checks, start with a small mixed-provider sample when model versions change. Rotate the remaining smoke probes in partitions before a release. Recheck suspicious rows on the same upstream and reserve new held-out inputs before adjusting an estimator. Keep live runs outside release gates and pull-request jobs.
