# Text tokenizer evidence for 16 specialist models and aliases

Version 1.9.0 moves 16 of the 24 remaining generic estimates to a documented reference, family estimate or partial reconstruction. Fourteen select an external tokenizer. Two retain the same bundled token counts and now identify the model behind that choice. All 16 use estimate quality for the hosted identifier. The common suites run on the same 137 inputs for every member of the original 152-ID cohort. [Per-model inventory](../models.md) · [Common inputs and scoring](proxy-coverage.md)

| Catalog identifiers | Local text tokenizer | Evidence and limits |
| --- | --- | --- |
| `qwen3-omni-flash` | Qwen3 Omni Instruct | Qwen describes the text encoder. Intel’s serialized checkpoint matches Qwen’s 151,643 ordinary vocabulary IDs, 151,387 ordered merges and 33 added-token definitions. The check also covers normalization and pre-tokenization. [Technical report](https://arxiv.org/html/2509.17765v1#S2.SS3) · [Artifact audit](../evidence/qwen-specialist-results.json) |
| `qwen3.5-omni-plus`, `qwen3.5-omni-flash` | Qwen3.5 | The authors identify the Qwen3.5 text tokenizer and describe both serving variants. Five pinned Qwen3.5 checkpoints supply a byte-identical tokenizer file. [Technical report](https://arxiv.org/html/2604.15804v1#S2.SS3) · [Registry hashes](../../data/artifacts.json) |
| `qwen-mt-flash`, `qwen-mt-plus`, `qwen-mt-lite` | Qwen3 | The provider describes the translation family as fine-tuned from Qwen3. All three published Flash/Plus examples report nine output tokens. The Qwen tokenizer reproduces the totals and all nine chunk boundaries in each of two streams. The generic estimate gives eight tokens for two examples. The examples translate the same sentence. Lite has family evidence only. Translation instructions can substantially increase input usage. [Provider guide](https://docs.qwencloud.com/developer-guides/text-generation/qwen-mt) · [Replay](../evidence/qwen-specialist-results.json) |
| `qwen-vl-ocr`, `qwen3-vl-plus` | Qwen3-VL | The provider names Qwen3-VL as the current OCR model’s architecture. For VL Plus the published checkpoint’s chat template reproduces one 11-token request. Its visible reply encodes to 11 tokens against 12 reported. Neither result validates image counting. [OCR guide](https://docs.qwencloud.com/developer-guides/multimodal/ocr) · [VL measurements](../evidence/qwen-specialist-results.json) |
| `gemini-pro-latest` | Gemini 3.1 Pro SDK reference | Four archived single-turn Google responses on May 29–30, 2026 identify the served model as `gemini-3.1-pro-preview`. On each input both the candidate and generic raw count are one below the reported total. The response model field identifies the candidate. A floating alias may resolve differently later. [Archived requests](../evidence/sdk-recording-results.json) |
| `gemini-3-pro-image` | Gemini 3 Pro SDK reference | Google identifies the image model’s base. One text-to-image request has eight raw prompt tokens under both the family reference and the baseline. The service reports nine text input tokens. Image output usage is excluded. [Google announcement](https://blog.google/innovation-and-ai/products/nano-banana-pro/) · [Archived request](../evidence/sdk-recording-results.json) |
| `glm-4.5-flash` | GLM-4.5 | Eight saved requests across Z.ai’s standard and coding endpoints contain four distinct single-turn inputs. Allowing five framing tokens reproduces all four input totals. The old estimate matches three under the same allowance. On all five replies ending in a stop, the candidate’s visible and reasoning counts together fall exactly three tokens below reported output. These offsets describe the archive. The library returns raw counts. [Field-by-field replay](../evidence/sdk-recording-results.json) |
| `glm-4.7-flashx`, `glm-5.3-flashx-legal` | GLM-4.7-Flash and GLM-5.3-Flash, respectively | The gateway describes the 4.7 variant’s family, and Zhipu documents the legal specialization in the 5.3 Flash family. We use the open family tokenizers. Hosted raw-count accuracy for these two IDs remains unmeasured. [4.7 FlashX listing](https://vercel.com/ai-gateway/models/glm-4.7-flashx/about) · [5.3 FlashX Legal model description](https://docs.bigmodel.cn/cn/guide/models/vlm/glm-5.3-flash) |
| `magistral-medium-latest` | Magistral Small 2509 Tekken | Mistral lists the retired Medium alias under 2509. Small’s tokenizer with the official SDK template reproduces two archived input totals, 4 and 5, and the only complete archived reply, 61. Its two raw output fields sum to 58 before SDK framing. The requests are short English greetings. [Mistral model card](https://docs.mistral.ai/models/magistral-medium-1-2-25-09) · [Replay](../evidence/reasoning-route-results.json) |
| `gpt-daybreak-blue-latest`, `gpt-daybreak-red-latest` | o200k_base | OpenAI’s deprecated model cards identify GPT-5.6 Sol and GPT-5.6 Cyber, respectively. OpenAI tiktoken 0.14.0 resolves both names to o200k_base. The selected encoding gives the same numbers as the previous fallback. The guide notes that routing depends on access and may change. [Blue model card](https://developers.openai.com/api/docs/models/gpt-daybreak-blue-latest) · [Red model card](https://developers.openai.com/api/docs/models/gpt-daybreak-red-latest) · [Alias resolution](https://developers.openai.com/api/docs/guides/daybreak) |

## Eight unresolved identifiers in 1.9.0

Version 1.10.0 adds word-level evidence for three Grok routes. [Current estimates and measurements](grok-words-and-remaining-models.md)

| Identifiers | What the public evidence supports |
| --- | --- |
| `grok-4.3` | On 50 shared strings the generic baseline matches 28 counts, the Grok 2 conversion matches 22 and Grok 1 matches four. Total absolute errors are 52, 151 and 545 tokens respectively. [Comparison](../evidence/reasoning-route-results.json) |
| `grok-4.20-0309-reasoning`, `grok-4.20-0309-non-reasoning`, `grok-4.20-multi-agent-0309` | A common greeting produces 127, 125 and 13,601 reported input tokens on the respective archived routes. The last used a third-party multi-agent endpoint. Request usage alone gives no raw vocabulary for these IDs. [Archived requests](../evidence/sdk-recording-results.json) |
| `sonar-reasoning-pro`, `sonar-deep-research` | DeepSeek-R1 gives 448 and 979 tokens for two Reasoning Pro replies with reported counts of 450 and 979. For the longer input it predicts 381 against 250 reported. The generic baseline matches both published Deep Research input totals. [Request and response comparisons](../evidence/reasoning-route-results.json) |
| `amazon.nova-2-lite-v1:0` | The archived OpenRouter request for a three-token greeting reports 99 input tokens. The first-generation Nova digit rule lacks independent validation on this generation. [Recording](../evidence/sdk-recording-results.json) · [First-generation measurements](../evidence/nova-results.json) |
| `gemini-3.1-flash-live-preview` | A model-specific public tokenizer or measured raw-text comparison for the Live route remains unavailable in this evaluation. The catalog returns a generic text estimate. [Google model description](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-live-preview) |

## Offline reproduction

Build the Rust release, set `LEXCOUNT_LIBRARY` and provision the referenced tokenizer assets as described in the [common evaluation instructions](proxy-coverage.md#reproduce-locally). The scripts read archived data and never send prompts to a model. The ReqLLM checkout must contain commit `d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f` and its fixture blobs.

```sh
git clone https://github.com/agentjido/req_llm req_llm
python3 -m pip install Jinja2==3.1.6 sentencepiece mistral-common==1.13.1
python3 scripts/eval/score_sdk_recordings.py --repo req_llm --cache tokenizers --output sdk.json
python3 scripts/eval/verify_qwen_specialists.py --repo req_llm --sources sources/omni --cache tokenizers --fetch --output qwen.json
python3 scripts/eval/score_reasoning_routes.py --sources sources/reasoning --diagnostics sources/diagnostics --cache tokenizers --fetch --output reasoning.json
```

After filling the source cache, omit `--fetch` to reproduce the results offline. The reports retain counts, source references and model names. The archives supply the original messages.
