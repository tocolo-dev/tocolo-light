# Qwen Character, Qwen Flash and Gemini Flash aliases

## Qwen Character

Alibaba links a token-ID table from the logit-bias instructions in its Qwen Character family guide. The original Chinese table contains 151,643 ordinary IDs. Every ID decodes to the same displayed string with both Qwen2.5-7B-Instruct and Qwen3-8B. Qwen3.5-9B matches 282 IDs. The English copy converts nonbreaking spaces to ordinary spaces in ten entries. The original includes 1,457 strings containing the Unicode replacement character, so the table alone cannot distinguish every underlying byte sequence. It also omits the pre-tokenizer and merge instructions. Lexcount uses the pinned, Apache-licensed Qwen3-8B tokenizer to supply these rules locally. [Family guide and table](https://help.aliyun.com/zh/model-studio/role-play) · [Vocabulary comparison and file hashes](../evidence/qwen-character-results.json)

On 15 published Plus Character response records, the local tokenizer exactly matched 14 completion counts and missed the other by one token. The generic baseline matched zero and accumulated 152 tokens of absolute error. The scorer sums all choices when the example requests two completions. It uses the original Chinese samples because the English documentation translates the examples while retaining the recorded usage values. [Provider examples](https://help.aliyun.com/zh/model-studio/role-play) · [Individual results](../evidence/qwen-character-results.json)

Twelve records also have an adjacent, complete request body that can be paired with reported input usage. For example, Lexcount counts 112 raw tokens across three messages where the API reports 134 for the request. Other examples with the same raw count report between 129 and 134. The library returns ordinary content counts. These examples establish no universal chat overhead. The Flash Character and Japanese Plus Character routes use a partial family estimate based on the shared guide. Only Plus Character has direct reply comparisons in this study.

## Qwen Flash

An independent study submitted the same 20 caption and conversation requests, with the same instructions and settings, to Qwen Flash and Qwen Plus in Beijing. Each route reported 8,117 input tokens in aggregate. The Qwen Plus mapping has a separate 50/50 hosted diagnostic result with the Qwen3-8B tokenizer. The Qwen Flash route now uses that tokenizer as a partial estimate. The study reports a single sum for each model, which leaves individual request errors unknown. [Flash measurement](https://github.com/belliedmonkey/belliedmonkey-translator/issues/592#issuecomment-6183404443) · [Plus control](https://github.com/belliedmonkey/belliedmonkey-translator/issues/592#issuecomment-6183546218) · [Qwen Plus diagnostic comparison](../evidence/hosted-probe-results.json)

## Gemini Flash and Flash Lite aliases

A public July 2026 study submitted the same 600 synthetic cases with two system prompts to Gemini Flash Latest, Gemini Flash Lite Latest and a GPT-4o snapshot. Each request ran twice. For each route that gives 2,400 recorded calls and 1,200 distinct request payloads. The scorer reconstructs the original UTF-8 prompts and verifies their hashes, the file digests, the requested aliases and agreement between repeated runs. These are real provider measurements on synthetic text. The CSV records the requested alias and lacks a resolved serving-version field. Google documents that these aliases can change. [Pinned capture](https://github.com/samirrc2/ai-foundation-model-aml-false-positives/tree/ecf29b7a33aefa52c3f29c9dd9c3d2120b84d57f/data/capture) · [Capture implementation](https://github.com/samirrc2/ai-foundation-model-aml-false-positives/blob/ecf29b7a33aefa52c3f29c9dd9c3d2120b84d57f/capture/agent.py) · [Google’s alias policy](https://developers.googleblog.com/continuing-to-bring-you-our-latest-models-with-an-improved-gemini-2-5-flash-and-flash-lite-release/)

We kept both runs and system-prompt variants for each case on the same side of a deterministic split. For each tokenizer and prompt variant we fit one request offset on 396 cases and evaluated the other 204. Both Gemini routes gave identical input measurements on this workload. The table shows held-out exact matches per alias across both variants.

| Candidate | Held-out requests matched | Largest held-out error |
| --- | ---: | ---: |
| Generic o200k_base | 8/408 | 144 |
| Gemma 2 SentencePiece | 60/408 | 38 |
| Gemma 3 SentencePiece | 408/408 | 0 |
| Gemma 4 tokenizer | 408/408 | 0 |

Gemma 3 and Gemma 4 each needed a two-token request offset. GPT-4o matched its own o200k_base control on all 408 held-out requests after its fitted 11-token offset. The two Gemma tokenizers also tied on all distinct visible replies. Both matched 1,237/1,490 Flash output totals and 1,061/1,118 Flash Lite totals. Lexcount selects the smaller Gemma 3 artifact (4.7 MB versus 32.2 MB) as a partial raw-text estimate for both aliases. The results cover a historical workload of structured English prompts. The public counts leave the precise vocabulary revision and present-day routing unresolved. [All scores, offsets and controls](../evidence/gemini-alias-results.json)

## Remaining translation routes

Two official translation streams supplied nine nonempty spans and nine output tokens apiece. Both Qwen3 and Qwen3.5 reproduced every span. The generic estimator matched the typographic apostrophe example on MT Plus and merged two spans in the straight-apostrophe example on MT Flash. Each stream reported 56 input tokens including translation instructions. These two recordings provide too little evidence to select a raw input tokenizer for the translation routes. [Original examples](https://help.aliyun.com/zh/model-studio/qwen-mt-api) · [Stream boundary checks](../evidence/qwen-character-results.json)

## Offline verification

Set LEXCOUNT_LIBRARY to the release shared library. Provision the Qwen3-8B, Qwen2.5-7B-Instruct, Qwen3.5-9B, Gemma 2, Gemma 3 and Gemma 4 tokenizers. The Qwen scorer uses Python tokenizers and tiktoken in addition to the native library. Its fetch option downloads public documents and study comments for the first run. Omit it to use the existing source cache.

```sh
python3 scripts/eval/score_qwen_character.py --sources sources/qwen-character --cache tokenizers --fetch --output qwen-character.json
git clone https://github.com/samirrc2/ai-foundation-model-aml-false-positives sources/gemini-aliases
python3 scripts/eval/score_gemini_aliases.py --repo sources/gemini-aliases --cache tokenizers --output gemini-aliases.json
```
