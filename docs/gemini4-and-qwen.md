# Gemini 4 and Qwen Max text estimates

## Gemini 4 Carbon and Hydrogen

Three complete text requests on Cloudflare have the same serialized input and settings across Gemini 4 Argon, Carbon and Hydrogen. The reported input totals are 68 for a coding request with a system instruction, 101 for a multi-turn coding conversation, and 62 for a single user message. Each model has its own response ID. A second public experiment returned 439, 1,151 and 76 input tokens for both Argon and Hydrogen on code, data extraction and a short response task. The different message layouts preclude a single overhead correction. [Paired request hashes and totals](gemini4-results.json) · [Independent input recordings](responses-results.json) · [Cloudflare Carbon examples](https://developers.cloudflare.com/ai/models/google/gemini-4-carbon/) · [Hydrogen examples](https://developers.cloudflare.com/ai/models/google/gemini-4-hydrogen/)

Lexcount selects the same **partial Gemma 3 estimate** for Carbon and Hydrogen as for Argon. Only Argon has a direct comparison on the 50 diagnostic strings. The service measurements above establish agreement on six matching requests for Hydrogen and three for Carbon. They leave broader vocabulary equivalence uncertain. Variable agent and tool context can dominate input totals. [Argon diagnostic and fixed-prefix results](diagnostic-validation.md) · [Argon examples](https://developers.cloudflare.com/ai/models/google/gemini-4-argon/)

## Gemini 4 Neon

On 23 distinct training requests reconstructed from public game transcripts, Gemma 2 matched 16 service totals after fitting a constant request overhead. Gemma 3 matched one and the generic tokenizer matched three with their own fitted offsets. On the 11 reserved hands, Gemma 2 matched five exactly and missed six by one token. The generic tokenizer matched zero and missed by as many as ten. For this workload the fitted Gemma 2 offset was 107 tokens. The library returns only the raw text estimate. Two public Cloudflare examples additionally provide distinct request totals for Neon. Differences in their message layouts make them insufficient to determine a fixed framing rule. [Game replay and methodology](frontier-validation.md) · [Held-out errors](card-request-results.json) · [Cloudflare Neon examples](https://developers.cloudflare.com/ai/models/google/gemini-4-neon/)

## Additional check using visible replies

We re-encoded exact visible response strings and compared their lengths to the recorded **output** usage. The table shows sums of absolute differences in tokens. Repetition of the same text with the same recorded count contributes once per model and source. The experiment runner concatenates visible model output. The scorer uses reported text output tokens and excludes thought tokens. Generation can produce different token sequences for the same final string, so these measurements provide a consistency check and supply no exact raw-input labels. [Full results and exclusions](gemini4-results.json) · [Experiment and model output extraction](https://github.com/gnana70/gemini-4-hydrogen-tests/blob/060073b44bddcb822d5555d517b7280806a64df6/hydrogen_tests.py)

| Model and source | Distinct replies | Generic | Gemma 2 | Gemma 3 |
| --- | ---: | ---: | ---: | ---: |
| Carbon, Cloudflare | 3 | 126 | 7 | 5 |
| Hydrogen, Cloudflare | 3 | 98 | 12 | 11 |
| Hydrogen, independent experiment | 8 | 1,328 | 61 | 54 |
| Argon, Cloudflare | 4 | 176 | 17 | 33 |
| Argon, independent experiment | 7 | 1,388 | 70 | 57 |
| Neon, Cloudflare | 2 | 52 | 6 | 6 |

The scorer accepts complete, text-only responses tagged with the requested model version. It verifies a digest of the extracted request, response ID, timestamp, usage and visible text for each model page. Raw request bodies, generated replies and signatures are excluded from the distributed report. To reproduce it, point LEXCOUNT_LIBRARY at the release library and provision the Gemma 2 and Gemma 3 artifacts. The fetch option retrieves public documentation. Omit it to use saved pages offline. [Scorer](../scripts/score_gemini4.py)

```sh
python3 scripts/fetch_tokenizer.py gemini-4-neon --cache tokenizers
python3 scripts/fetch_tokenizer.py gemini-4-carbon --cache tokenizers
git clone https://github.com/gnana70/gemini-4-hydrogen-tests sources/experiment
python3 scripts/score_gemini4.py --cache tokenizers --experiment sources/experiment --sources sources/cloudflare --fetch --output results.json
```

## Qwen Max

The DashScope SDK lists qwen-max in its supported local tokenizers and pins the SHA-256 of the Qwen-7B-Chat vocabulary. Lexcount reproduces the SDK's NFC normalization, ranked BPE pattern, 208 special-token spellings and packing of long input into windows of up to 100,000 Unicode scalars. A missing artifact falls back to the labeled generic estimate. The vocabulary is provisioned separately under the Qwen model license. The other Qwen routes retain their own model mappings. [SDK model list and vocabulary digest](https://github.com/dashscope/dashscope-sdk-python/blob/6ecd574b90d3e02a2de3710032616d956fe14733/dashscope/legacy_1x/tokenizers/tokenizer.py) · [SDK text encoder](https://github.com/dashscope/dashscope-sdk-python/blob/6ecd574b90d3e02a2de3710032616d956fe14733/dashscope/legacy_1x/tokenizers/qwen_tokenizer.py) · [Upstream vocabulary and terms](https://huggingface.co/Qwen/Qwen-7B-Chat/tree/93a65d34827a3cc269b727e67004743b723e2f83)

All 31 application prompts, 56 edge cases and 50 diagnostic strings matched DashScope 2.1.5 locally. On the application set the old generic estimator matched just one prompt and missed by up to 1,202 tokens. On the edge set it matched 24 and missed by up to 50. This verifies compatibility with the named SDK. Direct production counts for these inputs remain unavailable. [Application scores](common-prompt-results.json) · [Edge scores](tokenizer-edge-results.json) · [SDK comparison code](../scripts/compare_proxies.py)
