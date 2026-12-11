# Gemini Live and Sonar raw-text estimates

Version 1.11.0 gives 149 of the original 152 identifiers a published tokenizer, a documented family estimate or a measured reconstruction when their assets are installed. Two identifiers changed. The table distinguishes comparisons against the candidate tokenizer from measurements of the hosted route. [Inventory of all 314 IDs](../models.md) · [Public receipts and per-corpus counts](../evidence/live-and-sonar-results.json)

| Identifier | Installed text backend | Agreement with a second implementation of the candidate | Direct hosted evidence |
| --- | --- | ---: | --- |
| `gemini-3.1-flash-live-preview` | Gemini 3 Pro SDK reference, using Gemma 3 SentencePiece | 137/137 | The provider names the base model. Raw text accuracy on the Live route is unmeasured. |
| `sonar-deep-research` | DeepSeek-R1, estimated | 137/137 | Three public requests and two replies, detailed below. |

## Gemini Live

Google DeepMind's model card identifies Gemini 3 Pro as the base of Gemini 3.1 Flash Audio and explicitly includes Flash Live. Google's SDK maps the base model to its cleaned Gemma 3 SentencePiece vocabulary. Lexcount uses this asset for caller-supplied text. It gives a different count from the old generic estimate on 106 of 137 shared prompts. Audio, transcriptions, session history and Live framing are outside this mapping. [DeepMind model card, p. 2](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-1-Flash-Audio-Model-Card.pdf) · [Pinned SDK mapping](https://github.com/googleapis/python-genai/blob/d4c3c9efa278a0022392baf8386b0a0e4dec5125/google/genai/_local_tokenizer_loader.py)

The Google cookbook contains saved Live usage records, but the commit that selected this particular Live model changed the code while retaining earlier outputs. Those outputs predate the model selection, so this evaluation excludes them. [Cookbook change](https://github.com/google-gemini/cookbook/commit/7f03d09dc4fd6b3dfd7076e20cd1b54feed22315)

## Sonar Deep Research

| Archived unit | Reported | Generic o200k_base | DeepSeek-R1 |
| --- | ---: | ---: | ---: |
| Request fields, API discussion 220 | 74 | 74 | 76 |
| Request fields, API discussion 276 | 19 | 19 | 19 |
| Request fields, forum 468 | 581 | 547 | 581 |
| Returned message content, forum 468 | 1,649 | 1,652 | 1,649 |
| Content and separate reasoning field summed, OpenRouter issue 10 | 3,945 | 3,874 | 3,932 |

In forum 468 the system and user field counts were 16 and 565 with R1. Their sum and the returned content length both matched the reported usage without an offset. The service separately reported 136,270 reasoning tokens and 8,405 citation tokens. Across the three input examples the summed absolute error fell from 34 to 2 tokens. Two of the three inputs were short, and most of the gain comes from one longer request. The method keeps estimate quality. The API migration also means these historical measurements cannot identify the tokenizer behind a later Agent API preset. [Request and response trace](https://community.perplexity.ai/t/468/1) · [Earlier requests](../evidence/reasoning-route-results.json) · [Independent OpenRouter response](../evidence/nova-sonar-results.json) · [Perplexity migration announcement](https://community.perplexity.ai/t/sonar-is-moving-to-the-agent-api/5802)

## Three generic estimates

- **Sonar Reasoning Pro.** DeepSeek-R1 counted 458 tokens for a 460-token English math reply. It also counted all 321 tokens of a different recorded message whose finish reason was null. In a January 2026 Chinese reply, the service reported 442 tokens. Llama 3.3 counted 442, o200k_base counted 402 and R1 counted 309. The candidates agreed on both input fields in that request. Together with the earlier longer request, these examples leave both the tokenizer and its stability across dates unresolved. The Postman example preserves the reply and omits the resolved input variable, so its reported input total is excluded from scoring. [Recorded comparisons](../evidence/live-and-sonar-results.json) · [Earlier longer input](../evidence/reasoning-route-results.json)
- **Amazon Nova 2 Lite.** The generic estimate reproduced 26 of 50 diagnostic counts. On four independent multilingual requests the generic estimate's total absolute error was seven tokens after fixing the request offset on a greeting. Those measurements have yet to identify the vocabulary. [Diagnostics](../evidence/hosted-probe-results.json) · [Bedrock replay](../evidence/nova-sonar-results.json)
- **Grok 4.20 Multi-Agent.** The word rule used for the direct 4.20 chat routes increased total absolute error from 37 to 44 tokens on four multi-agent replies. Multi-agent input accounting also includes substantial orchestration context. [Held-out replies](../evidence/grok-word-results.json)

## Reproduction

After building the release library, set `LEXCOUNT_LIBRARY` to its path. Provision the pinned assets for both changed IDs and the Llama control. The scorer verifies the public source bytes or recorded reply digest. It retains only numeric results and source references in the report. Omit `--fetch` to replay cached public sources offline. [Shared corpus setup](proxy-coverage.md#reproduce-locally)

```sh
python3 -m pip install tokenizers==0.22.2 sentencepiece
for model in gemini-3.1-flash-live-preview sonar-deep-research meta-llama/Llama-3.3-70B-Instruct; do
  python3 scripts/fetch_tokenizer.py "$model" --cache tokenizers
done
python3 scripts/eval/score_live_and_sonar.py --cache tokenizers --sources sources/sonar --diagnostics sources/diagnostics --fetch --output live-and-sonar.json
```
