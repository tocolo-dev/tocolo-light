# Recent hosted text models

Lexcount 1.3.0 adds public evidence for six IDs from the original generic cohort. Four GPT IDs keep the same numeric o200k_base count with a measured method label. MiniMax-M4 and Gemini 3.5 Flash-Lite select a different tokenizer when the corresponding artifact is installed. All six return estimate quality. [Full model inventory](../models.md) · [Mapping sources](../../data/text_mappings.json)

## Direct OpenAI Responses measurements

The archive preserves the Korean room-movement documents, the exact extraction prompt, the response schema and per-request input usage. An independently established six-token frame predicts the plain request totals shown below. For structured extraction, the scorer reassembles each 50-line chunk, fits one offset on document seeds 0–1, then predicts totals on seeds 2–4. The number of available documents differs by model. Counts for these related chunks measure performance on this workload. Use the raw text operation for the supplied content or the single-user operation for the plain request estimate. [Shared bilingual replay and MiniMax first-party measurements](reading-validation.md) [Pinned source and original runner](https://github.com/jeonghoon-ad/learning-to-read-events/tree/88c799958057a4af1fbc401929c1c07bd6a2b980/s5_room_swap) · [Machine-readable results](../evidence/responses-results.json)

| Model | Plain totals matched | Structured training matches | Fitted structured overhead | Structured holdout matches |
| --- | ---: | ---: | ---: | ---: |
| GPT-6.1 Sol | 15/15 | 56/56 | 76 | 84/84 |
| GPT-6.1 Terra | 15/15 | 56/56 | 76 | 84/84 |
| GPT-6.2 Sol | 6/6 | 42/42 | 86 | 60/60 |
| GPT-6 Luna | 15/15 | 56/56 | 76 | 84/84 |

A separate archive supplies 100 English arithmetic prompts for each of eight routes. The scorer verifies both the question and formatted payload hashes. GPT-6 Astra, GPT-6.1 Sol, GPT-6.2 Sol and GPT-6.2 Astra all return 53 input tokens for a local count of 47. The 100 questions use one template with different numbers, so this measures consistency on a narrow input. The report records the other four routes alongside their transport. Agent CLI traffic includes additional context. [Arithmetic receipts](https://github.com/teamchong/pxpipe/tree/7de7a6b89f1a957038dc20370bc495f0137978b0/eval/model-quality/results) · [Scorer](../../scripts/eval/score_responses.py)

## Archived multi-message requests

The tournament archive contains seeded games, game actions, player configurations and recorded OpenRouter input usage. The scorer replays all actions, reconstructs the system and user strings from the pinned formatter and verifies each hand against the saved game, including cards and stacks. It scores single-attempt successful requests, deduplicates identical inputs per route and excludes conflicting records. One Kimi input had conflicting records. The 559 qualifying requests before deduplication cover nine routes. [Tournament source](https://github.com/JohnnyTheTank/triple-action-poker-bench/tree/c70356f131fe0616efb299c9b3de457ffc503c11) · [Replay](../../scripts/eval/replay_card_prompts.mjs) · [Full results](../evidence/card-request-results.json)

Every third hand is held out. For each route and tokenizer, the scorer learns the median difference between training request totals and the sum of the two local text counts. The baseline gets its own fitted overhead. The generated states vary between players and games, so route denominators differ. The shared game template limits how widely these results generalize. [Scorer](../../scripts/eval/score_card_requests.py)

| Route | Generic baseline exact on holdout | Selected method exact on holdout | Largest selected-method error |
| --- | ---: | ---: | ---: |
| MiniMax-M4 | 0/17 | 17/17 | 0 |
| GPT-6.2 Astra | 20/20 | 20/20 | 0 |
| Claude Fable 5.2 | 0/26 | 26/26 | 0 |
| Claude Opus 5.5 | 0/24 | 24/24 | 0 |
| Qwen3.8-Max | 0/18 | 18/18 | 0 |
| GLM-5.4 | 2/18 | 14/18 | 15 |
| Kimi K3.1 Pro | 1/17 | 8/17 | 3 |
| DeepSeek V4 Pro | 1/12 | 5/12 | 99 |
| Gemini 4 Neon | 0/11 | 5/11 | 1 |

For MiniMax-M4 the M3.1 Flash artifact matches 40/40 training requests and 17/17 held-out requests with a 192-token overhead for this route. The M2 candidate also fits this workload, leaving the actual M4 vocabulary undetermined. For GPT-6.2 Astra the two-message overhead is 10. Neither overhead is added to raw text counts.

## Gemini measurements

A public comparison reports that the Gemma 4 31B tokenizer was exactly one token below Gemini 3.5 Flash-Lite on 16 multilingual, code and other samples. This is third-party evidence. The article provides partial examples and aggregate results, so the full set has not been replayed here. Lexcount uses the pinned Gemma tokenizer as a raw-text estimate. [Published comparison](https://ziptools.dev/blog/gemini-token-counter)

Four additional published prompts cover Sudoku, code, data extraction and a short response. Gemini 3.8 Flash returned 143, 418, 1,131 and 47 tokens respectively. Each is one above its local estimate. The Gemini 4 Hydrogen and Argon routes have variable gaps. The per-model JSON uses the current Argon and Hydrogen estimates. [Gemini 4 family comparisons](gemini4-and-qwen.md) The fixture records the original text and repeat counts. Repeats of the same prompt are one case in this comparison. [Google request fixture](../../tests/fixtures/google_requests.json) · [Source experiments](https://github.com/gnana70/gemini-4-hydrogen-tests/tree/060073b44bddcb822d5555d517b7280806a64df6) · [Per-model counts](../evidence/responses-results.json)

## Reproduce from public archives

Build the release library and provision the tokenizer cache as described in the [common-prompt evaluation](proxy-coverage.md#reproduce-locally). Set LEXCOUNT_LIBRARY to the resulting shared library. Use Node 22.17+ for TypeScript stripping. Both scorers read immutable Git objects and run offline after setup. The checkout must include the pinned commits listed in the results.

```sh
git clone https://github.com/jeonghoon-ad/learning-to-read-events events
git clone https://github.com/teamchong/pxpipe pxpipe
git clone https://github.com/JohnnyTheTank/triple-action-poker-bench poker
npm install --prefix replay-work --ignore-scripts zod@3.25.76
python3 scripts/eval/score_responses.py --events events --pxpipe pxpipe --cache tokenizers --output responses.json
python3 scripts/eval/score_card_requests.py --poker poker --replay-work replay-work --cache tokenizers --output cards.json
```
