# Candidate tokenizers for Grok and Sonar

We applied seven existing tokenizers to the visible text of the same public replies. For Grok 4.20 Multi-Agent, none reproduced any of the four complete, tool-free replies. Switching from the generic tokenizer to cl100k_base reduced total absolute error from 37 to 31 tokens, but cl100k_base still missed each reply by 3–11 tokens. H200K missed by 67 tokens in total. These are output observations. They do not isolate the cost of input text in the multi-agent system. [Public multi-agent examples](https://developers.cloudflare.com/ai/models/xai/grok-4.20-multi-agent-0309/) · [All candidates and individual counts](remaining-candidate-results.json)

Sonar Reasoning Pro also gives conflicting evidence about candidates. For the Chinese reply, Llama 3.3 matched the reported 442 tokens and DeepSeek-R1 counted 309. For the English math reply, DeepSeek-R1 counted 458 against a reported 460 and Llama counted 475. These two examples differ in both content and date. They do not establish a language-based selection rule. An earlier longer request also disagrees with the DeepSeek candidate. [Earlier input and reply comparisons](live-and-sonar.md) · [Chinese response](https://community.perplexity.ai/t/3555/1) · [English response](https://www.postman.com/ai-on-postman/perplexity/documentation/w7cqeup/perplexity)

## Held-out Grok comparisons

The table gives the **sum of absolute errors in tokens**. Compare candidates within a row. A row with three short replies represents a different workload from a row with four long replies. The Grok word candidate uses the published Grok 2 merge ranks within ASCII words. The Grok emoji rule and plain o200k_base happened to produce identical counts on these particular replies. [Word rule](grok-words-and-remaining-models.md) · [Full results](remaining-candidate-results.json)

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

For the gateway, the replay uses complete recorded JSON responses with one visible assistant message. On direct xAI Chat Completions it verifies that the total equals input, visible completion and reasoning combined. On the multi-agent Responses route, it subtracts the reported reasoning component from output usage and excludes search and tool-call responses. Model-generated text can use different token boundaries from re-encoding the final string. An output match gives weaker evidence about an input tokenizer than paired input counts. [Gateway examples](https://developers.cloudflare.com/ai/models/xai/grok-4.7/) · [Replay code](../scripts/score_remaining_candidates.py)

Build the release library, set `LEXCOUNT_LIBRARY`, and provision the candidates in the report’s `candidate_models` object with the existing tokenizer installer. The replay uses the Python evaluation environment from the Grok word comparison. The fetch flag downloads public archives, and a populated source directory supports offline replay.

```sh
python scripts/score_remaining_candidates.py --cache ./tokenizers --sources ./sources --fetch --output ./remaining-candidate-results.json
```

## Grok 4.5 through 4.7 on the same inputs

The three routes returned identical counts on all 50 YFarmX diagnostic strings. A separate archive contained 35 identical first-request prompts across all three routes. Grok 4.5 and 4.6 reported identical input totals on **35/35**. Grok 4.7 reported exactly **1,036 more tokens on 35/35**. This supports shared text sizing on those inputs. The fixed difference applies to that archive’s request context. Its cause and applicability to other clients are unknown. [Paired observations](grok-rank-splits.json) · [Benchmark archive](https://github.com/tokenwaster/llm-testing-public/tree/0edab2520244ef34e1572959d0b3c1be335a46a4) · [YFarmX measurements](https://yfarmx.com/ai/models/)

We independently varied the vocabulary merge ranks and the rule that splits text before BPE. Using both published Grok 2 components yielded 11/50 exact diagnostic counts, compared with 18/50 for ordinary o200k_base. With a per-route offset fitted only on training prompts, the complete Grok 2 candidate’s weighted absolute percentage error ranged from 22.59% to 30.06% across the three long-request holdouts. Ordinary o200k_base ranged from 1.89% to 2.46%. The four combinations also missed every one of the four complete Grok 4.20 Multi-Agent replies. The experiment supplies evidence against inheriting the entire Grok 2 tokenizer for these routes. [Reference V1 splitting rule](https://github.com/vllm-project/vllm/blob/v0.14.0/vllm/tokenizers/grok2.py) · [Per-model results](grok-rank-splits.json)

```sh
python scripts/score_grok_rank_splits.py --cache ./tokenizers --sources ./sources/gateway \
  --diagnostics ./sources/diagnostics --traces ./sources/traces --fetch --output ./grok-rank-splits.json
```
