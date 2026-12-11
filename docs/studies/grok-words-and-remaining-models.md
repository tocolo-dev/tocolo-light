# Grok word boundaries and the five remaining generic estimates

Lexcount 1.10.0 uses a partially reconstructed tokenizer for Grok 4.3 and the two direct Grok 4.20 0309 chat routes. With the pinned asset installed, 147 of the original 152 identifiers now select model-specific estimates, published references or exact tokenizers. All 152 received the same 137 text prompts. Only some of those prompts have independent hosted measurements. The inventory gives both the method and the available comparison counts for each identifier. [Inventory](../models.md) · [Common evaluations](proxy-coverage.md)

## Evidence for the Grok word rule

A Grok 4.3 recording split the end of an English reply into the chunks ` whispering`, ` nebula`, ` stard` and `ust`. The ordinary ranks published for Grok 2 reproduced all 17 chunks of the reply when used inside ASCII words. Generic o200k_base produced 20 tokens. Across 11 recorded streams on three routes, the new profile reproduced every visible chunk boundary in 10 streams, compared with seven for o200k_base. Transport chunks can combine tokens. These observations support a segmentation hypothesis. The independent measurements below use reported usage. [Pinned ReqLLM archive](https://github.com/agentjido/req_llm/tree/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/xai) · [Per-stream comparisons](../evidence/grok-word-results.json)

The runtime splits ordinary text with the o200k_base pattern. For pieces consisting of ASCII letters and at most one leading space, it applies the published Grok 2 merge ranks. Every other piece uses o200k_base. The older Grok 2 tokenizer applied wholesale had higher error on the 50 Grok 4.3 diagnostics. The new method reports estimate quality. Its vocabulary file is separately provisioned under the xAI Community License Agreement. [Upstream tokenizer](https://huggingface.co/xai-org/grok-2/tree/daf4395a80ad177386cfe39641b64fc12b1d70ed) · [Full-tokenizer comparison](../evidence/reasoning-route-results.json)

| Route | Long ReqLLM output, reported | Generic prediction | Word-rule prediction | Absolute error across four additional Cloudflare replies, generic → word rule |
| --- | ---: | ---: | ---: | ---: |
| `grok-4.20-0309-non-reasoning` | 100 | 103 | 100 | 37 → 20 |
| `grok-4.20-0309-reasoning` | 3,000 | 3,067 | 3,015 | 38 → 21 |
| `grok-4.3` | 1,195 | 1,255 | 1,200 | 44 → 39 |
| `grok-4.20-multi-agent-0309` | — | — | — | 37 → 44 |

The three direct routes expose visible completion usage separately from reasoning in these recordings. Across the 12 additional replies the summed absolute error fell from 119 to 80 tokens. All 12 still had a residual. For single-user inputs we estimated the framing separately for each route from one ReqLLM greeting. On three common Cloudflare requests per direct route, adding that fixed offset reproduced 9/9 totals with the word rule and 6/9 with the generic count. The library returns raw text counts and omits the fitted offsets. On the 50 shared Grok 4.3 diagnostic strings the word rule matched 30 counts, up from 28, and reduced total absolute error from 52 to 50. [Examples, source URLs and per-request measurements](../evidence/grok-word-results.json) · [Diagnostic results](../evidence/hosted-probe-results.json)

## Remaining generic estimates in 1.10.0

Version 1.11.0 updates Gemini Live and Sonar Deep Research. [Current model-specific evidence](live-and-sonar.md)

| Identifier | Current evidence |
| --- | --- |
| `grok-4.20-multi-agent-0309` | The word rule increased total error on four complete text-only Responses API replies, after subtracting reported reasoning tokens. [Public replay](../evidence/grok-word-results.json) |
| `amazon.nova-2-lite-v1:0` | Two Bedrock recordings repeat the same five inputs. Fitting a 46-token offset on “Hi” gave generic errors of 0, −3, −2 and +2 tokens on English, German, Chinese and Thai. An alternative Cohere tokenizer gave six tokens of total absolute error versus seven. On the same four inputs both Claude controls reproduced every total with their respective greeting offsets. The Nova sample distinguishes generations but gives limited evidence for choosing a vocabulary. [Multilingual replay](../evidence/nova-sonar-results.json) · [50 Nova diagnostic observations](../evidence/hosted-probe-results.json) |
| `sonar-deep-research` | A public OpenRouter response reported 3,945 completion tokens and included separate content and reasoning text. Counting the two fields separately and summing them gave 3,874 for o200k_base, 3,893 for Llama 3.3 and 3,932 for DeepSeek-R1. The single response has no field-level token breakdown. The generic estimate matched two previously recorded request totals. [Response comparison](../evidence/nova-sonar-results.json) · [Earlier requests](../evidence/reasoning-route-results.json) |
| `sonar-reasoning-pro` | DeepSeek-R1 closely matches two complete replies, but its raw prediction for a longer request exceeds the reported total by 131 tokens. The R1-1776 mirror has a tokenizer file byte-identical to the tested DeepSeek-R1 artifact. [Pinned R1-1776 mirror](https://huggingface.co/unsloth/r1-1776/tree/ec87419327b1992adb8828c0508e7dd3c9da0abb) · [Request and reply comparisons](../evidence/reasoning-route-results.json) |
| `gemini-3.1-flash-live-preview` | The Live route still lacks a verified model-specific tokenizer or a sufficient set of text-only measurements in the sources evaluated here. [Provider model description](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-live-preview) |

## Reproduce from public archives

Build the release library and set `LEXCOUNT_LIBRARY` as in the common evaluation. Install the Grok 2 ranks for `grok-4.3` and the candidate assets for `deepseek-ai/DeepSeek-R1`, `meta-llama/Llama-3.3-70B-Instruct` and `command-a-plus-05-2026` with the repository installer. The scripts read archived web pages, issues and pinned git blobs. Passing `--fetch` retrieves missing public files. Subsequent runs can replay the cache offline. The Grok script also compares the Rust predictions with an independent Python implementation on all 137 shared inputs. [Common evaluation setup](proxy-coverage.md#reproduce-locally)

```sh
git clone https://github.com/agentjido/req_llm req_llm
git clone https://github.com/spoecker/aws-th-community-day-2026-bedrock-fundamentals bedrock
python3 -m pip install tiktoken==0.14.0 regex
python3 scripts/eval/score_grok_words.py --repo req_llm --cache tokenizers --sources sources/grok --diagnostics sources/diagnostics --fetch --output grok.json
python3 scripts/eval/score_nova_sonar.py --repo bedrock --cache tokenizers --sources sources/remaining --fetch --output nova-sonar.json
```
