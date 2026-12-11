# Candidate tokenizers for Grok and Sonar

We applied seven existing tokenizers to the visible text of the same public replies. For Grok 4.20 Multi-Agent, none reproduced any of the four complete, tool-free replies. Switching from the generic tokenizer to cl100k_base reduced total absolute error from 37 to 31 tokens, but cl100k_base still missed each reply by 3–11 tokens. H200K missed by 67 tokens in total. These are output observations. They do not isolate the cost of input text in the multi-agent system. [Public multi-agent examples](https://developers.cloudflare.com/ai/models/xai/grok-4.20-multi-agent-0309/) · [All candidates and individual counts](../evidence/remaining-candidate-results.json)

Sonar Reasoning Pro also gives conflicting evidence about candidates. For the Chinese reply, Llama 3.3 matched the reported 442 tokens and DeepSeek-R1 counted 309. For the English math reply, DeepSeek-R1 counted 458 against a reported 460 and Llama counted 475. These two examples differ in both content and date. They do not establish a language-based selection rule. An earlier longer request also disagrees with the DeepSeek candidate. [Earlier input and reply comparisons](live-and-sonar.md) · [Chinese response](https://community.perplexity.ai/t/3555/1) · [English response](https://www.postman.com/ai-on-postman/perplexity/documentation/w7cqeup/perplexity)

## Held-out Grok comparisons

The table gives the **sum of absolute errors in tokens**. Compare candidates within a row. A row with three short replies represents a different workload from a row with four long replies. The Grok word candidate uses the published Grok 2 merge ranks within ASCII words. The Grok Unicode rule and plain o200k_base happened to produce identical counts on these particular replies. [Word rule](grok-words-and-remaining-models.md) · [Full results](../evidence/remaining-candidate-results.json)

| Route and recording | Replies | o200k_base | Grok word candidate | H200K |
| --- | ---: | ---: | ---: | ---: |
| Grok 4.20 non-reasoning, gateway | 4 | 37 | 20 | 380 |
| Grok 4.20 reasoning, gateway | 4 | 38 | 21 | 359 |
| Grok 4.3, gateway | 4 | 44 | 39 | 257 |
| Grok 4.20 Multi-Agent, gateway | 4 | 37 | 44 | 67 |
| Grok 4.5, gateway | 6 | 48 | 43 | 240 |
| Grok 4.6, gateway | 3 | 12 | 4 | 43 |
| Grok 4.7, gateway | 3 | 5 | 1 | 43 |
| Grok 4.6 Build, CLI | 2 | 13 | 18 | 70 |

The public terminal benchmark records a requested model of `grok-4.6` and a returned assistant model of `grok-4.6-build`. We joined the history to inference events by session and loop index, deduplicating eight repeated inference log entries in the second run. The 36- and 51-call sessions each ended with one tool-free reply. Their respective non-reasoning usage totals were 348 and 253. The generic counter predicted 337 and 251. The word rule predicted 332 and 251. Together with the gateway results, this leaves insufficient evidence for extending the Grok 4.20 word rule to 4.6. [Frozen benchmark recordings](https://huggingface.co/datasets/AgentNativeResearchLab/tbs-grok4.6-trajectories/tree/49b8c0768c1e7655dfb51855f8a2c4883c6fe7b9)

For the gateway, the replay uses complete recorded JSON responses with one visible assistant message. On direct xAI Chat Completions it verifies that the total equals input, visible completion and reasoning combined. On the multi-agent Responses route, it subtracts the reported reasoning component from output usage and excludes search and tool-call responses. Model-generated text can use different token boundaries from re-encoding the final string. An output match gives weaker evidence about an input tokenizer than paired input counts. [Gateway examples](https://developers.cloudflare.com/ai/models/xai/grok-4.7/) · [Replay code](../../scripts/eval/score_remaining_candidates.py)

Build the release library, set `LEXCOUNT_LIBRARY`, and provision the candidates in the report’s `candidate_models` object with the existing tokenizer installer. The replay uses the Python evaluation environment from the Grok word comparison. The fetch flag downloads public archives, and a populated source directory supports offline replay.

```sh
python scripts/eval/score_remaining_candidates.py --cache ./tokenizers --sources ./sources --fetch --output ./remaining-candidate-results.json
```

## Grok 4.5 through 4.7 on the same inputs

The three routes returned identical counts on all 50 YFarmX diagnostic strings. A separate archive contained 35 identical first-request prompts across all three routes. Grok 4.5 and 4.6 reported identical input totals on **35/35**. Grok 4.7 reported exactly **1,036 more tokens on 35/35**. This supports shared text sizing on those inputs. The fixed difference applies to that archive’s request context. Its cause and applicability to other clients are unknown. [Paired observations](../evidence/grok-rank-splits.json) · [Benchmark archive](https://github.com/tokenwaster/llm-testing-public/tree/0edab2520244ef34e1572959d0b3c1be335a46a4) · [YFarmX measurements](https://yfarmx.com/ai/models/)

We independently varied the vocabulary merge ranks and the rule that splits text before BPE. Using both published Grok 2 components yielded 11/50 exact diagnostic counts, compared with 18/50 for ordinary o200k_base. With a per-route offset fitted only on training prompts, the complete Grok 2 candidate’s weighted absolute percentage error ranged from 22.59% to 30.06% across the three long-request holdouts. Ordinary o200k_base ranged from 1.89% to 2.46%. The four combinations also missed every one of the four complete Grok 4.20 Multi-Agent replies. The experiment supplies evidence against inheriting the entire Grok 2 tokenizer for these routes. [Reference V1 splitting rule](https://github.com/vllm-project/vllm/blob/v0.14.0/vllm/tokenizers/grok2.py) · [Per-model results](../evidence/grok-rank-splits.json)

```sh
python scripts/eval/score_grok_rank_splits.py --cache ./tokenizers --sources ./sources/gateway \
  --diagnostics ./sources/diagnostics --traces ./sources/traces --fetch --output ./grok-rank-splits.json
```

## Direct Grok 4.3 token IDs

A public September probe of xAI’s raw tokenization endpoint recorded four pieces for `Reply with OK.`. Grok 2 and o200k_base produced the same four text boundaries. Their IDs distinguish the vocabularies. The separate `Hello world!` observation gives a count of three and supplies no IDs. Both records name Grok 4.3. Neither identifies the vocabulary used by the Multi-Agent endpoint. [Archived response and model](https://git.spboucher.ai/doc-api/blob/86732237e10038a5be5a596547e19e3200e11a5d/generated/fragments/endpoints/xai-models-management.json) · [Second probe](https://git.spboucher.ai/doc-api/blob/86732237e10038a5be5a596547e19e3200e11a5d/generated/fragments/endpoints/xai-inference.json) · [Replay results](../evidence/grok-rank-splits.json)

| Token piece | Recorded Grok 4.3 ID | Published Grok 2 ID | o200k_base ID |
| --- | ---: | ---: | ---: |
| `Reply` | 19974 | 30825 | 25968 |
| ` with` | 550 | 510 | 483 |
| ` OK` | 16655 | 13487 | 11339 |
| `.` | 174 | 174 | 13 |

## Screening the installed tokenizer catalog

We compared 40 distinct pinned generative tokenizer files and six bundled or reconstructed controls on 17 publicly recorded inputs and replies. Each input prediction sums the counts of its visible message strings. Each reply prediction counts the recorded assistant text. The report includes the source, message hashes, provider usage and every candidate's prediction in the same order. [All 46 candidates and individual counts](../evidence/catalog-candidate-results.json) · [ReqLLM recordings](https://github.com/agentjido/req_llm/tree/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/openrouter)

| Sonar Reasoning Pro candidate | Exact on five complete replies | Sum of absolute errors in tokens |
| --- | ---: | ---: |
| Llama 3.1 / 3.3 | 3/5 | 22 |
| o200k_base | 1/5 | 78 |
| DeepSeek-R1 | 2/5 | 137 |

Llama gave the closest overall output counts among these three. The four input receipts offered little evidence for changing the default. All 46 tokenizers predicted nine for one nine-token request and three for a four-token request. For a ten-token Chinese request, 41 candidates matched. The longer request included structured output and search options. Its reported input total was 250, while every tokenizer counted 364–439 tokens in the visible message text. The available observations leave the raw input tokenization unresolved. [Longer Sonar request](https://github.com/perplexityai/api-discussion/issues/312) · [Chinese request](https://community.perplexity.ai/t/3555/1)

For Grok 4.20 Multi-Agent, all candidates counted three tokens in the ReqLLM greeting. The route reported 13,601 input tokens. Subtracting the reported reasoning usage left 29 output tokens, while encoding the visible greeting produced 16–17. Across the other four Grok replies, two Mistral checkpoints matched one reply. No candidate matched any of the other three. The reconstructed Gemini 4 vocabulary also missed those five Grok replies. On Sonar’s longer input it counted 379 against the reported 250. These were the measurements available before the larger Sonar replay. Version 1.23.0 uses its results to select a Llama 3.3 estimate for Sonar Reasoning Pro. These reply counts alone left the tokenizer choice unresolved. [Sonar replay](sonar-history.md) [Grok gateway recordings](https://developers.cloudflare.com/ai/models/xai/grok-4.20-multi-agent-0309/) · [ReqLLM fixture](https://github.com/agentjido/req_llm/blob/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/openrouter/x_ai_grok_4_20_multi_agent/basic.json)

Venice’s separate Grok 4.20 Multi-Agent fixture used the same three-token user greeting with its system prompt enabled. Venice reported 14,191 input tokens including 10,432 cached tokens. After subtracting reasoning, the reported output was 41 tokens. The 46 candidate tokenizers counted 28–33 in the visible reply. The two gateways’ totals therefore provide no defensible fixed overhead for this greeting across deployments. [Venice fixture](https://github.com/agentjido/req_llm/blob/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/venice/grok_4_20_multi_agent/basic.json)

For an offline replay, install the tokenizer artifacts for the candidate IDs listed in the report, build the release library and set `LEXCOUNT_LIBRARY`. Clone ReqLLM with the pinned commit available. Use `--fetch` once to provision the other public recordings.

```sh
git clone https://github.com/agentjido/req_llm ./req_llm
python scripts/eval/score_catalog_candidates.py --cache ./tokenizers --sources ./sources --repo ./req_llm --fetch --output ./catalog-candidate-results.json
```

## Additional archive checks

Search Arena contains 4,893 conversation sides labeled `sonar-reasoning-pro-high`. The public Parquet schema records model parameters, messages, reasoning traces and search results, but has no provider input or output token fields. None of its Sonar Reasoning Pro trace message contents contained the JSON keys `prompt_tokens` or `completion_tokens`. Those conversations therefore provide no reference counts for testing a replacement tokenizer. [Pinned dataset and schema](https://huggingface.co/datasets/lmarena-ai/search-arena-24k/tree/fac8dcf86146c8773ef020095c5694c9b2bc98d7)

Across the twelve Cloudflare catalog revisions inspected through December 5, each Grok 4.20 Multi-Agent file contained the same five response IDs. Those revisions supply no additional independent measurements beyond the existing gateway comparison. [Cloudflare model history](https://github.com/cloudflare/cloudflare-docs/commits/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models/xai-grok-4.20-multi-agent-0309.json)


Candor Bench published another 180 Grok 4.20 Multi-Agent calls across factuality, sycophancy, pressure and calibration tasks. The archive retains the messages and responses, but all 180 raw response fields are null and the records omit provider usage. They supply no additional accuracy cases. [Pinned benchmark results](https://github.com/teddytennant/candor-bench/tree/316231c6a8b32be860173ca9a7e19720c7ef7279/results/grok-4.20-multi-agent-0309)

## Repeated requests to the Grok routes

On October 17, 2026, YFarmX submitted the same one-character prompt to Grok 4.20 Multi-Agent twice and observed 17,516 and 7,801 input tokens. A fixed overhead cannot reconcile the 9,715-token difference. Its comparison endpoint retains 26 observations from the shared diagnostic set. It marks 12 negative after overhead subtraction and 14 implausible. None qualifies as a raw-text reference. The hosted raw-text score is unavailable for this route. [YFarmX study](https://yfarmx.com/ai/llms/model-fingerprints/) · [Machine-readable source](https://yfarmx.com/api/model-compare?a=x-ai%2Fgrok-4.20-multi-agent&b=openai%2Fgpt-4o) · [Validated exclusions](../evidence/grok-chat-archive.json)

By contrast, the Hermes benchmark submitted two fixed, tool-free system/user requests directly to xAI Chat Completions. The coding request cost ten more input tokens than the arithmetic request on each of six runs for both Grok 4.20 single-agent routes and on one Grok 4.3 run. Both the local word-rule counter and the generic counter predict that difference. The repetitions give 13 paired observations of just one change in content. The published runner explicitly excludes Multi-Agent. [Pinned requests and runner](https://github.com/Julientalbot/hermes-grok-bench/tree/5c055a6139e9b1845ea5e883f4c97c1335838d2b/src/hermes_grok_bench) · [Per-run counts](../evidence/grok-chat-archive.json)

Separately, the single-agent OpenRouter route `x-ai/grok-4.20` had usable YFarmX counts on all 50 shared strings. They agree with the observed Grok 4.3 count on every string. The partial word-rule profile matched 30/50 on both routes, compared with 28/50 using o200k_base. This comparison preserves the gateway’s own route name. [Measured route](https://yfarmx.com/api/model-compare?a=x-ai%2Fgrok-4.20&b=openai%2Fgpt-4o)

```sh
git clone https://github.com/Julientalbot/hermes-grok-bench hermes
python scripts/eval/score_grok_chat_archive.py --repo hermes --sources ./sources --cache ./tokenizers --fetch --output grok.json
```

The xAI TypeScript SDK contains a three-token tokenizer test for Grok 4.6. Its test transport constructs the expected response locally. It supplies no observed count for Grok 4.20 Multi-Agent. The system card supplies separate evidence about deployment modes. [SDK test and mock response](https://github.com/xai-org/xai-sdk-ts/blob/ad456759e51a8003b8d2ac14a417bddf7ca5a2ba/test/tokenizer.test.ts)

## Grok 4.20 deployment modes

xAI describes single-agent and multi-agent operation as deployment modes of Grok 4.20 and describes evaluation of the final deployed checkpoint. In 1.33.0, `grok-4.20-multi-agent-0309` therefore inherits the partial raw-text profile of `grok-4.20-0309-reasoning`. Provisioning the Grok 2 ranks enables that profile. Without the asset, the package returns its labeled missing-asset estimate. Both modes use those published ranks only for ASCII word pieces. [xAI system card, §1](https://data.x.ai/2026-04-07-grok-4-20-model-card.pdf) · [Single-agent reconstruction](grok-words-and-remaining-models.md)

All 137 common inputs matched the single-agent profile and 32 yielded a different result from the old generic estimate. This verifies profile selection. Independent accuracy on raw multi-agent input is unknown. The single-agent OpenRouter comparator matched 30 of 50 raw-text diagnostics. The multi-agent route produced 17,516 and 7,801 input tokens for the same one-character prompt, and its four archived visible replies had aggregate absolute errors of 44 with the inherited estimate and 37 with the generic estimate. The library exposes only the caller’s text contribution as an estimate. Whole-request counting is unsupported. [Per-route observations](../evidence/grok-chat-archive.json) · [Reply comparisons](../evidence/grok-word-results.json)
