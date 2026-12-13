# Seven providers on the same text challenges

The December 5 Dubias archive records the request body, selected provider and streamed input usage for 36 English and Chinese challenges. We joined requests to responses, checked the returned model and generation ID, and collapsed retries of the same challenge. Across seven routes there were 281 attempts, 258 with a reported input total, and 237 distinct model/input pairs. Some tasks exceeded the collector’s output limit. A recorded input total remains usable even when the generated answer was incomplete. [Archive and file digests](https://github.com/Ikaleio/lm-detector-collections/releases/tag/archive-2026-12-05) · [Usage pairs and predictions](../evidence/dubias-route-results.json)

Of the 21 challenges with identical message bodies and usable input totals on **all seven routes**, 12 contain a single user message. The other nine include a system message. Every local single-user estimate matched all 12 shared totals. For comparison, we gave the generic o200k counter a separate framing allowance for each route, chosen to match the first common prompt. That baseline matched 45 of the 84 model/prompt pairs. These are on-corpus results. The five new chat offsets and the Ergo gateway offset were identified using these recordings.

| Tocolo ID | Pinned OpenRouter provider and effort | Tokens added to raw text | All distinct single-user matches | Generic baseline matches on the common 12 |
| --- | --- | ---: | ---: | ---: |
| `qwen4-max` | Alibaba, minimal | 22 | 24/24 | 8/12 |
| `kimi-k3.1-pro` | Moonshot AI MXFP4, none | 18 | 21/21 | 8/12 |
| `meta/muse-wonder` | Meta, low | 7 | 24/24 | 7/12 |
| `meta/muse-ember` | Meta, low | 8 | 24/24 | 7/12 |
| `stepfun/step-5` | StepFun FP8, low | 21 | 15/15 | 8/12 |
| `MiniMax-M4` | MiniMax, low | 198 | 24/24 | 2/12 |
| `amazon/ergo-1.0` | Amazon Bedrock Global, default | 67 | 24/24 | 5/12 |

The Qwen and Kimi counters use pinned family or model vocabularies. Both Muse routes use Llama 4 Maverick, and Step 5 uses Step 5 Preview. The installer obtains the byte-identical Maverick tokenizer from Red Hat’s public checkpoint and checks the original digest. [Redistributed tokenizer and license](https://huggingface.co/RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8/tree/2d711ab90b3c085135df9c666bd72d3731d1eb89) All hosted IDs report estimate quality. The scorer also records raw content lengths for the system-plus-user challenges. The additional tokens on that shape differ from the single-user values on six of the seven routes. [Pinned artifacts](../../data/artifacts.json) · [Route profiles](../../data/text_mappings.json)

## Existing counters on the same 12 user prompts

We also replayed four previously shipped counters with no changes to their vocabulary or request framing. Claude Fable 5.2 matched 12/12 common inputs and all 24 available single-user prompts. Gemini 4 Argon, Carbon and Hydrogen each matched 0/12. Each predicted one to nine tokens above the reported total, with 42 tokens of total absolute error across the common 12. Across the 24 single-user prompts on each Gemini route, half of its estimates were one token high. These discrepancies are visible even though total absolute error on the common 12 was lower than the 89 tokens from the calibrated generic baseline. [Individual results for all four comparison routes](../evidence/dubias-route-results.json) · [Independent Gemini reading-corpus errors](reading-validation.md)

## How well the profiles travel

- **Muse Wonder.** Its raw counter independently matched 50/50 YFarmX diagnostic strings, including multilingual text and code. Separately, oh-my-pi reports matching the changes in input usage from a one-character anchor on 17 texts for both Muse models. These studies support the choice of vocabulary. [YFarmX comparison](https://yfarmx.com/api/model-compare?a=meta%2Fmuse-wonder&b=openai%2Fgpt-4o) · [oh-my-pi verification](https://github.com/can1357/oh-my-pi/blob/b086cbe7e3c902ecc0a1f810cc3fe58346e98292/crates/natives/data/README.md)
- **Kimi K3.1 Pro.** Cloudflare’s three text-only examples reported 94, 96 and 92 input tokens. Each used 85 tokens beyond the local raw text count. The Moonshot MXFP4 profile would undercount each by 67. Two Cloudflare requests omitted reasoning effort and one selected maximum. This comparison cannot isolate the effect of provider from the effect of settings. [Cloudflare examples](https://developers.cloudflare.com/ai/models/moonshotai/kimi-k3.1-pro/)
- **Amazon Ergo.** A separate Bedrock Global Chat Completions request had 20 raw tokens and reported 87, matching the new profile. On an earlier OpenRouter reading corpus, the 100 English and Japanese inputs used allowances of 48 or 66. For a deployment using Amazon’s published default chat template, select the checkpoint or the existing `amazon.ergo-1.0` Tocolo ID. Select `amazon/ergo-1.0` for the observed Bedrock Global configuration. [Direct Bedrock request and response](https://computingforgeeks.com/amazon-ergo-bedrock-claude-code-codex-opencode/) · [Reading corpus](reading-validation.md)
- **MiniMax M4.** The 198-token profile predates this study. It matched all 24 distinct user requests here and two previously recorded plain-chat requests. [Original measurements](frontier-validation.md)

To replay, install the artifacts for the seven IDs and the Gemini 4 comparison profiles, install the zstd CLI and set `TOCOLO_LIBRARY` to the compiled library. The fetch option downloads public recordings and diagnostic sources. Subsequent runs use the downloaded files offline.

```sh
python scripts/eval/score_dubias_routes.py --archives ./recordings --sources ./sources --cache ./tokenizers --fetch --output ./dubias.json
```

## Responses endpoints

Three more routes have complete Responses request bodies and matching terminal input usage. The Z.ai Coding Plan archive specifies the direct subscription endpoint. The two GPT‑6.2 archives specify OpenRouter with OpenAI as provider and low reasoning effort. Each contains 24 distinct user-only requests plus 12 that also set the separate `instructions` field. All three routes matched every user-only total, including all 12 shared with the earlier eleven routes. [Per-request counts, request hashes and archive pins](../evidence/dubias-route-results.json)

| Tocolo ID | User-only offset and matches | Two text fields, relative to the sum of their raw counts |
| --- | --- | --- |
| `glm-5.4` | +12, 24/24 | +13, 12/12 |
| `gpt-6.2-astra` | +6, 24/24 | +10, 12/12 |
| `gpt-6.2-sol` | +6, 24/24 | +10, 12/12 |

The GLM counter requires the pinned GLM‑5.3 tokenizer and reports an estimate. The GLM single-user offset was derived from this archive. The GPT profiles already used a six-token frame before this comparison. The two-field results are observations for those request shapes. The package method accepts a single user string.

### Direct single-user Responses

For instructions, multi-turn inputs, calls and response formats, see the [direct API comparison](openai-requests.md).

In the [ReqLLM recordings](https://github.com/agentjido/req_llm/tree/cfae953f36c471f39cd9aee1038d3dce086ae973/test/support/fixtures/openai), 38 direct Responses requests to `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5.4`, `gpt-5.6-luna`, `o3` and `o3-pro` used six tokens in addition to the raw `o200k_base` count. They cover 12 distinct user strings of 3–691 tokens and include five streamed responses. Four of the same strings on GPT-4 used seven extra tokens. The [recording index](../evidence/responses-single.json) gives the served names, prompt hashes, reference counts and file selections for all 124 single-part observations, including the controls.

The observed input was one user message with one `input_text` part. The [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create) also accepts a string for user text. Tocolo estimates six extra tokens on the seven direct IDs for nonempty single-user text in these equivalent forms, including message content supplied as a string. The captures used no explicit reasoning setting or an effort of `none` or `low`. Use the original Responses payload. Chat Completions, gateway names, other aliases, prior state, tools, output formats and multi-part inputs keep their own accounting.

Of these 38 requests, 28 belong to the [larger public replay](../live-verification.md#replay-a-larger-public-sample). Matching those recordings checks the implementation against its source data. New prompts and serving revisions are needed to test how well this estimate transfers.

## DeepSeek, GLM and GPT

Four more Chat Completions recording sets test the newly implemented DeepSeek and GLM checkpoint templates. The two DeepSeek sets both requested `deepseek/deepseek-v4.1-flash` with DeepSeek as the provider. The first was recorded in September with effort omitted. The second was recorded in October with low reasoning effort. We used one Tocolo alias for each replay. They select the same checkpoint template. Both GLM sets selected Z.ai FP8 with effort omitted. [Recording files, route settings and input counts](../evidence/dubias-route-results.json)

| Wire model or recording | Distinct user-only matches | Extra tokens above raw content, one user | Extra tokens above raw contents, system plus user |
| --- | ---: | ---: | ---: |
| DeepSeek V4.1 Flash, September | 24/24 | 30 | 30 on 12/12 |
| DeepSeek V4.1 Flash, October | 24/24 | 30 | 30 on 12/12 |
| GLM‑5.3 Flash | 24/24 | 12 | 13 on 12/12 |
| GLM‑5.3 FlashX | 24/24 | 12 | 13 on 12/12 |

The existing GPT estimates also matched all available single-user totals in four additional recordings. Direct OpenAI Responses returned raw content plus six on 24/24 GPT‑6 Astra and 23/23 GPT‑6 Sol inputs. Two Sol requests lacked a usable input total. OpenRouter’s OpenAI Chat Completions route returned the same offset on 24/24 user inputs for both GPT‑6.1 Sol and Terra. All four recordings selected low reasoning effort. With a system instruction the observed offset was ten. [Usage and missing observations](../evidence/dubias-route-results.json)
