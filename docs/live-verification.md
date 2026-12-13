# Check Tocolo against provider usage

Use the [offline suite](../verification/README.md) on every change. Run [live probes](../scripts/validate_live.py) separately when you want new evidence about a hosted model. A tokenizer file can stay identical while a host changes its chat template, tool formatting or routing. The probes use fixed synthetic text and, in selected direct suites, generated images and PDFs. They never send application traffic or read prompts from your repository.

## Start with a plan

Run from the checkout with a current [Tocolo wheel](examples.md#python--nodejs--typescript) installed. Some chat templates require a local tokenizer. Automatic selection marks missing installations as `local tokenizer required`. Explicit selections fail if a required tokenizer is missing. Corrupt files still stop the plan. Set `--cache` to your own tokenizer directory or use `target/verification/assets` after verification setup.

```sh
python3 scripts/validate_live.py --refresh --models auto \
  --cache target/verification/assets --budget-usd 0.30 \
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

Use the public `id` for requests. A `canonical_slug` helps identify a release, but using it as the model name can change the selected capabilities or rates. In the December listing, `z-ai/glm-4.6v` has the slug `z-ai/glm-4.6-20251208`. Treating the latter as a dated model ID would select the text-only model.

### December 12, 2026 snapshot

| Weekly list | Eligible listings | Distinct Tocolo IDs | What to check |
| --- | ---: | ---: | --- |
| Text API, first 100 | 98 | 96 | Six free variants require `--include-free` |
| [Public text index](https://openrouter.ai/for-ai/#models-text), first 100 | 90 | 88 | Eight moving names point to other entries in the list |
| Embedding API, all 48 | 36 | 35 | Five batch variants and two contextual models need different requests |

The ranked command above planned 268 requests to 134 routes. It reserved 70,319 tokens and USD 0.0987. [OpenRouter's rankings](https://openrouter.ai/rankings) measure token traffic. The 98 eligible text listings include 41 with exact local raw tokenization. Only 15 also have exact local request counts for **both** smoke inputs. Even those need a receipt to establish the actual provider charge.

Two text listings were excluded. At rank 52 `scaledown/toolcall:free` advertised no output limit. At rank 83 `openai/gpt-6-luna:batch` requires batch execution. Among the included routes, [Luna Pro](https://openrouter.ai/openai/gpt-6-luna-pro) reuses the underlying Luna text estimate. The planner checks the dated slug and tokenizer metadata for seven such Pro modes, quotes the route separately and records `mode estimate`. This mapping applies only to planning. A Pro receipt cannot establish the base model's accuracy.

[Particle-1](https://particle.ai/blog/introducing-particle-1) uses a DeepSeek V4.1 Flash family estimate. Its [provider rates](https://docs.particle.ai/usage-billing) vary. The [Gemini 3.1 Flash Lite Preview listing](https://openrouter.ai/google/gemini-3.1-flash-lite-preview) has its own estimate. Use the gateway ID `openrouter/google/gemini-3.1-flash-lite-preview` for this route. Google [retired the direct preview](https://ai.google.dev/gemini-api/docs/changelog#05-25-2026).

## Plan across the catalog

The ordinary snapshot on the same day listed 466 chat and 43 embedding routes. With the full tokenizer cache and free variants disabled, the planner selected 253 routes from 37 vendor prefixes, using **246 distinct Tocolo IDs**. That covered 212 of 555 generation and reasoning IDs and 34 of 104 embedding IDs. The two Perplexity v2 Context checkpoints can count [raw text](multimodal.md#visual-retrieval-queries) locally. Their nested document inputs fall outside this planner. With `--include-free` the plan reached 264 routes and 250 IDs. An extra route can share a checkpoint, so listing coverage and unique release coverage answer different questions. See the [recent release breakdown](studies/model-gaps.md#recent-text-models).

The default selection included 186 direct route matches, 35 reviewed aliases, 18 checkpoint links, seven canonical slugs and seven Pro modes. Exclusions include unsupported endpoints, unmapped versions, moving aliases and [a preview listing served by another release](https://openrouter.ai/api/v1/models/google/gemini-2.5-pro-preview/endpoints). Review `skipped` after refreshing.

| Suite | Probes | Requests | Reserved tokens | Projected USD | Reserved USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `smoke` | English and multilingual code | 506 | 134,455 | 0.0343 | 0.2739 |
| `full` | Also multi-turn and a tool schema where supported | 941 | 342,638 | 0.1253 | 0.7798 |
| `extended` | Also Unicode whitespace and a longer JSON-lines sample where it fits | 1,441 | 762,191 | 0.3766 | 1.6297 |
| `korean` | Hangul composition, spacing and mixed-language chat | 1,012 | 281,074 | 0.0929 | 0.5761 |

These are local projections with a full tokenizer cache and room for every matched route in each plan. Each chat probe reserves one [output token](https://openrouter.ai/docs/api/reference/parameters), or 16 on the six routes that advertised only `max_completion_tokens`. Prices and availability change. The provider may reject small output limits, add hidden context or use a different tokenizer. A missing credential, gated route or rejected request yields no accuracy evidence.

## Check Korean inputs

Pass `--suite korean` to plan four plain text inputs per chat or embedding route. The first three use the same sentence, “KTX 표 구하기가 하늘의 별 따기네요.” The second decomposes the Hangul syllables (NFD). The third removes the spaces from the original. The last mixes casual Korean, jamo and an HTTP error. Automatic selection skips the route if any input exceeds its context limit or the budget cannot cover all four. Explicit selections fail planning in either case.

With the weekly selection above, this suite planned 536 requests, reserving 147,119 tokens and USD 0.2071. Compare `raw_delta_error` against `korean_nfc` on the same served model and upstream. A mismatch can come from host-side normalization. Keep the [original string](studies/korean-tokenizers.md#why-normalization-matters) unchanged when counting.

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

Read `by_quality` before interpreting a match rate. A request with exact raw text may still need an estimate for messages, attachments or tools. `by_observed_length` separates totals below 500 tokens, where a single missed token exceeds 0.2%, from longer requests.

- `within_one` counts absolute errors of zero or one. `within_0_2_percent` requires a positive reference and tests `500 × absolute error ≤ observed tokens` before rounding. Divide by `positive_observations`.
- `median_absolute_relative_error` weights each positive observation equally. `wape` divides **all** absolute errors by the sum of observed tokens. Both are fractions. A WAPE of 0.01 means 1%. Neither measure limits the size of a single miss.
- For context limits inspect `max_under` and `under_p95`. The latter is the nearest-rank 95th percentile of the shortfall across all observations, with zero shortfall for matches and overcounts. Future inputs can exceed both.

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
| Anthropic Messages | 6 | 5 | −28 to 0 |
| Google generateContent | 5 | 0 | −98 to +21 |

The raw text count matched five of the 22 routed embedding observations. Including the checkpoint’s single-sequence markers raised that to 20. The 17 with a pinned Hugging Face tokenizer all matched the default postprocessor. Thirteen added two tokens. Qwen3-Embedding 4B and 8B added one. Both Perplexity v1 checkpoints added none. The two remaining differences were Gemini Embedding 001 (one token low) and Mistral Embed (two low). Use the [per-input limits](multimodal.md#short-text-windows) to avoid reserving those positions twice. A single prompt cannot establish which postprocessor a host uses.

These are diagnostics on selected prompts. They do not establish an accuracy rate for a model, a gateway or the catalog. For example, two Gemma 4 checkpoints with verified local chat templates counted 16 tokens on the same user text. Their respective hosts reported 10 and 19. Pin the served ID and upstream when investigating an offset.

The offline `closed` lane also parses real recorded [Nova Pro](https://github.com/agentjido/req_llm/blob/cfae953f36c471f39cd9aee1038d3dce086ae973/test/support/fixtures/openrouter/amazon_nova_pro_v1/basic.json) and [Grok 4.3](https://github.com/agentjido/req_llm/blob/cfae953f36c471f39cd9aee1038d3dce086ae973/test/support/fixtures/openrouter/x_ai_grok_4_3/basic.json) usage. On the same visible three-token input, the recorded totals were 3 and 133. Local generic chat framing gave 10 on both. The Grok request included a reasoning setting. Two observations cannot establish a constant correction.

## Complex request regressions

After [preparing the cache](../verification/README.md), run `python3 scripts/verification/run.py closed`. This replays saved responses offline. The [recording list](../verification/references.json) pins the source file, interaction, route, model and comparison field for each case from [RubyLLM](https://github.com/crmne/ruby_llm/tree/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes) and [Pydantic AI](https://github.com/pydantic/pydantic-ai/tree/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests). The 42 comparisons from 24 files include development examples and known misses. Use them to catch regressions. The sample was deliberately selected for these cases, so its match rate cannot predict overall accuracy.

| What to compare | Cases | How to read the result |
| --- | ---: | --- |
| [OpenAI](studies/openai-requests.md) | 15 | Eleven Responses and two Chat generations use reported input usage. Two `responses/input_tokens` preflights use the returned count directly. |
| [Claude Messages](studies/claude-tool-history.md) | 6 | Count normal, newly cached and cache-read input once each. For example, 4 + 19 + 6,323 gives 6,346 input tokens. |
| [Gemini attachments](studies/gemini-media.md) | 13 | Compare four images, three PDFs and six audio parts to reported modality counts. In these PDF recordings the service labels page images as `IMAGE`. |
| [Gemini service comparisons](studies/gemini-media.md#why-a-total-can-still-differ) | 8 | Four pairs have identical recorded request bytes but different reported prompt counts on the Developer API and Vertex AI. Each pair uses one local estimate. |

In `usage_recordings.complex_inputs`, a negative error means the estimate was low. The [replay](../scripts/verification/recorded_requests.py) verifies source digests before parsing and checks the observed value against the pin. The receipt retains counts and identifiers. It omits prompt bodies, media, headers and outputs.

Each local breakdown must sum to the total. The fields listed under `requires` must contribute tokens. This matters when an overestimate could look better if the counter dropped an entire PDF. For a single-modality comparison, the gate checks that field against the recording. For a full request, it checks the total. The absolute error must stay within that sample’s `max_error`.

The four Gemini pairs have two different observations per request. They check byte identity across services, both observations and a separate `local_baseline` for the bare model ID. This baseline protects existing behavior. It makes no claim about which service an application uses. Review both services before changing it.

## Replay a larger public sample

The [Claude analysis](studies/claude-messages.md#evidence-and-limits) separates measured request changes from the remaining uncertainty around tools, schemas and media. The six direct Messages rows above overlap the larger sample below.

With the current wheel, PyYAML, Hugging Face `tokenizers` and the verified cache installed, point the script at a local [ReqLLM checkout](https://github.com/agentjido/req_llm/tree/cfae953f36c471f39cd9aee1038d3dce086ae973/test/support/fixtures) at commit `cfae953f36c471f39cd9aee1038d3dce086ae973`.

```sh
python3 scripts/verification/public_usage.py /path/to/req_llm \
  --cache target/verification/assets --out target/live/public-usage.json
```

The [manifest](../verification/public-usage.json) selects recorded request bodies with attributable usage for supported endpoints. A digest binds the selected paths to the contents. The script checks 393 recordings, including 283 direct and 110 routed calls, with 348 distinct serialized bodies. The sample overlaps the release suite. Do not add their totals. Some models share an identical input. Tool prompts, system messages and structured responses account for many of the larger errors.

Use a fresh `--out` and pass the earlier file to `--baseline` to compare absolute errors on the same requests. Report improvements, regressions and unchanged rows separately. Hold out other inputs before fitting changes. The script works offline and never replays the prompts over a network.

Start with `exact_mismatches`. A zero error on an estimate contributes to `matches` but does not establish exactness. Use `total_absolute_error` for accumulated misses and `signed_error` for net bias (local minus recorded). Positive and negative misses can cancel. Inspect `under_by_10_or_more`, `over_by_10_or_more` and the nearest-rank 95th percentile of absolute error. A small group can have a single outlier as its 95th percentile.

Use `by_controls` to distinguish declarations, actual call and result history, prior reasoning, signatures, remote context, media and output schemas. A request with multiple controls appears once under their combined label. The `other` group can still include history or system messages. Compare `cases` with `wire_bodies` to see when the same bytes went to different models. Different serialized bodies can still share a prompt.

At `bb2cf39`, 178 of the 393 totals matched and 241 were within one token. Replaying the archived [Claude tool histories and headers](studies/claude-tool-history.md) on December 13, 2026 raised those counts to 189 and 259. Total absolute error fell from 4,745 to 3,179 tokens. Nineteen requests improved and none worsened. This is a regression set with repeated prompts.

| Local request quality | Requests | Matches | Within one | Within 0.2% | Sum of absolute errors / observed tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact | 11 | 11 | 11 | 11 | 0 / 52 |
| Estimate | 382 | 178 | 248 | 185 | 3,179 / 36,172 |

The 11 exact claims cover nine embedding inputs and two routed chats. The [Gemini comparison](studies/gemini-media.md#why-a-total-can-still-differ) explains how an SDK check can pass while recorded usage differs.

## Direct provider checks

Use these when you need a first-party count before generation. The endpoints receive only fixed [synthetic probes](../scripts/verification/direct_inputs.py). No account is required to plan or replay a run.

| Provider | Example model | Environment variable for execution | Endpoint |
| --- | --- | --- | --- |
| `anthropic` | `claude-sonnet-4-6` | `ANTHROPIC_API_KEY` | [Messages count](https://platform.claude.com/docs/en/build-with-claude/token-counting) |
| `openai` | `gpt-6.1-terra` | `OPENAI_API_KEY` | [Responses input tokens](https://developers.openai.com/api/docs/guides/token-counting) |
| `gemini` | `gemini-3.8-flash` | `GEMINI_API_KEY` | [Gemini Developer API countTokens](https://ai.google.dev/api/tokens) |

An input count can succeed when generation is unavailable. In a December 13 check, the count endpoint returned ten tokens for GPT-5 mini while Responses returned HTTP 404 with `model_not_found`. With the same credentials and prompt, GPT-6.1 Terra returned ten for both. [Paired results and limits](studies/direct-preflights.md#what-a-preflight-can-establish)

First generate a plan. Review the requested models, input hashes, token reserve and number of calls. Direct endpoints have no quoted price in the planner. A zero USD projection says nothing about account quotas or charges.

```sh
python3 scripts/validate_live.py --provider openai --models gpt-6.1-terra \
  --suite documents --budget-tokens 50000 --cache target/verification/assets \
  --out target/live/docs-plan.json
```

To send the requests, supply the corresponding key through your environment or secret manager. Repeat the command with `--execute --expect-plan target/live/docs-plan.json` and **replace** the output path with `--out target/live/docs-run.json`. Keep credentials out of commands, receipts and version control. The [same replay command](#read-and-replay-the-evidence) works with the new receipt.

| Direct suite | Providers | Requests per model | What changes |
| --- | --- | ---: | --- |
| `documents` | All three | 5 | Text alone, a bitmap, the same pixels as a scanned PDF, a selectable layer over that scan and a text PDF |
| `pdf-detail` | OpenAI | 4 | Low and high detail on the same PDF in user input and a function result |
| `pdf-layout` | OpenAI | 6 | [Partial raster, near and far captions, one mark and a diagram at both detail levels](studies/direct-preflights.md#figures-on-a-page) |
| `citations` | Anthropic | 10 | Citations off and on for text, custom chunks and a searchable PDF, plus four variants of references in an earlier answer |
| `tool-history` | Anthropic, OpenAI | 4 | A declared tool, one call, parallel calls, reversed replies |
| `interleaved` | Anthropic | 4 | Manual thinking off and on, each with and without the interleaved thinking header |

The text suites also work on direct endpoints. Keep each comparison group intact. A route must fit its required probes before selection. Use a model that accepts the relevant controls. A rejected call stays in the receipt and contributes no count.

The direct responses do not identify a deployment revision. In these receipts `served` repeats the requested ID. Google [redirects some older names](https://ai.google.dev/gemini-api/docs/deprecations). See [preflight and generation differences](studies/direct-preflights.md) before comparing across surfaces.

Replay verifies the provider and complete preflight body, including Gemini’s nested model. When the Gemini response includes known modality counts that sum to the total, the receipt keeps those counts. For Anthropic, `betas` records the measured flag. The flag travels in the HTTP header and contributes to `probe_sha256`. The two requests in a header-only pair have the same `request_sha256`, which fingerprints the body.

For recurring checks, reserve new prompts before tuning an estimate. Rotate small batches when versions change and investigate large undercounts on the same upstream. Use actual generation usage to check a billing assumption.
