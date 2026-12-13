# Gemini 4 and Qwen2.5-Max text estimates

## Reconstructed Gemini 4 vocabulary

Version 1.19.0 uses the oh-my-pi count model for Argon, Carbon and Hydrogen. The authors modified Gemma 3’s SentencePiece vocabulary using observed prompt usage. Tocolo verifies the compressed file by SHA-256 at installation and load time. The file is installed separately under the Gemma terms. A cache containing only the older Gemma 3 file continues to use the previous raw-text estimate. [Upstream model and methodology](https://github.com/can1357/oh-my-pi/blob/b086cbe7e3c902ecc0a1f810cc3fe58346e98292/crates/natives/data/README.md) · [Modification notice and terms](https://github.com/can1357/oh-my-pi/blob/b086cbe7e3c902ecc0a1f810cc3fe58346e98292/crates/natives/data/gemini4-NOTICE.txt)

On a separate English and Japanese reading workload, the Vertex single-user estimate missed all 100 recorded Google totals on each of Argon, Carbon and Hydrogen. Mean absolute error was higher in Japanese. [Route and language breakdown](reading-validation.md)

On the shared 31 application prompts, 56 edge cases and 50 diagnostics, the raw counter matched a Python SentencePiece implementation of the same rules on 137/137. The hosted comparisons below measure service agreement separately. [Implementation parity](../evidence/gemini4-vocabulary-results.json)

The raw-text operation preserves leading and trailing whitespace. It uses the reconstructed merge vocabulary, splits at lowercase-to-uppercase letter boundaries, counts literal U+2581 as three byte tokens, and groups up to 31 consecutive CRLF pairs per token. The single-user operation estimates the complete prompt for a plain text-only user message on the measured Google Vertex route. It includes 31 framing tokens after trimming trailing ECMAScript whitespace and absorbing up to 30 leading line feeds. It requires the reconstructed file. Provider-added instructions and other request shapes can change the total. [Published boundary observations](https://github.com/can1357/oh-my-pi/blob/b086cbe7e3c902ecc0a1f810cc3fe58346e98292/crates/natives/fixtures/gemini4-hydrogen-boundaries.json)

| Model and public test | Cases | Previous raw estimate, exact | Reconstructed raw estimate, exact | Largest raw error, previous → reconstructed |
| --- | ---: | ---: | ---: | ---: |
| Argon, YFarmX diagnostics | 50 | 28 | 38 | 6 → 6 |
| Argon, independent fixed-prefix deltas | 24 | 12 | 17 | 7 → 3 |
| Argon, same email task in 41 languages | 41 | 10 | 18 | 14 → 4 |
| Hydrogen, upstream content holdout | 24 | 7 | 13 | 30 → 2 |
| Hydrogen, upstream boundary holdout | 24 | 9 | 11 | 68 → 9 |

The two Hydrogen holdouts compare raw estimates to reported input usage minus the recorded 31-token frame. Using the single-user operation directly against full usage gave 18/24 exact matches on the content holdout and 21/24 on the boundary holdout. Its maximum errors were two and one token respectively. On a separate Cloudflare archive, it matched both available single-user Argon requests (46 and 62 tokens) and one each on Carbon and Hydrogen (62 each). The same 62-token prompt occurs on all three routes. Carbon has the least direct evidence in this comparison. [Per-case results](../evidence/gemini4-vocabulary-results.json) · [Cloudflare examples and output comparisons](../evidence/gemini4-results.json) · [Jonhisking’s TokenSave language measurements, CC BY 4.0](https://tokensave.app/data/language-tax-index)

Neon keeps its Gemma 2 estimate. On 11 held-out game requests, fitting a separate constant framing offset for each candidate on 23 other requests gave Gemma 2 five exact predictions with a maximum error of one token. The new vocabulary missed every holdout, with a maximum error of 16. [Neon candidate scores](../evidence/gemini4-vocabulary-results.json) · [Game replay and scope](frontier-validation.md)

```sh
python scripts/fetch_tokenizer.py gemini-4-argon --cache ./tokenizers
tocolo --cache ./tokenizers text gemini-4-argon 'Hello world'
tocolo --cache ./tokenizers user-message gemini-4-argon 'Hello world'
```

To reproduce the comparison, also provision `gemini-2.5-pro` and `gemini-4-neon`. Install Python SentencePiece and the zstd CLI for the independent raw-text check. Build the release library and set `TOCOLO_LIBRARY` to its absolute path. Use the game checkout and Node replay directory from the game evaluation. The first run fetches the archived fixtures. Omit `--fetch` to replay them offline. [Game evaluation setup](frontier-validation.md#reproduce-from-public-archives)

```sh
python scripts/eval/score_gemini4_vocabulary.py --cache ./tokenizers --sources ./sources/gemini4 --diagnostics ./sources/diagnostics --poker ./poker --replay-work ./replay-work --fetch --output ./gemini4-vocabulary-results.json
```

## Gemini 4 Carbon and Hydrogen

Three complete text requests on Cloudflare have the same serialized input and settings across Gemini 4 Argon, Carbon and Hydrogen. The reported input totals are 68 for a coding request with a system instruction, 101 for a multi-turn coding conversation, and 62 for a single user message. Each model has its own response ID. A second public experiment returned 439, 1,151 and 76 input tokens for both Argon and Hydrogen on code, data extraction and a short response task. The different message layouts preclude a single overhead correction. [Paired request hashes and totals](../evidence/gemini4-results.json) · [Independent input recordings](../evidence/responses-results.json) · [Cloudflare Carbon examples](https://developers.cloudflare.com/ai/models/google/gemini-4-carbon/) · [Hydrogen examples](https://developers.cloudflare.com/ai/models/google/gemini-4-hydrogen/)

Earlier Tocolo releases selected the same Gemma 3 estimate for Carbon and Hydrogen as for Argon. Only Argon has a direct comparison on the 50 diagnostic strings. The service measurements above establish agreement on six matching requests for Hydrogen and three for Carbon. They leave broader vocabulary equivalence uncertain. Variable agent and tool context can dominate input totals. [Argon diagnostic and fixed-prefix results](diagnostic-validation.md) · [Argon examples](https://developers.cloudflare.com/ai/models/google/gemini-4-argon/)

## Gemini 4 Neon

On 23 distinct training requests reconstructed from public game transcripts, Gemma 2 matched 16 service totals after fitting a constant request overhead. Gemma 3 matched one and the generic tokenizer matched three with their own fitted offsets. On the 11 reserved hands, Gemma 2 matched five exactly and missed six by one token. The generic tokenizer matched zero and missed by as many as ten. For this workload the fitted Gemma 2 offset was 107 tokens. The library returns only the raw text estimate. Two public Cloudflare examples additionally provide distinct request totals for Neon. Differences in their message layouts make them insufficient to determine a fixed framing rule. [Game replay and methodology](frontier-validation.md) · [Held-out errors](../evidence/card-request-results.json) · [Cloudflare Neon examples](https://developers.cloudflare.com/ai/models/google/gemini-4-neon/)

## Additional check using visible replies

We re-encoded exact visible response strings and compared their lengths to the recorded **output** usage. The table shows sums of absolute differences in tokens. Repetition of the same text with the same recorded count contributes once per model and source. The experiment runner concatenates visible model output. The scorer uses reported text output tokens and excludes thought tokens. Generation can produce different token sequences for the same final string, so these measurements provide a consistency check and supply no exact raw-input labels. [Full results and exclusions](../evidence/gemini4-results.json) · [Experiment and model output extraction](https://github.com/gnana70/gemini-4-hydrogen-tests/blob/060073b44bddcb822d5555d517b7280806a64df6/hydrogen_tests.py)

| Model and source | Distinct replies | Generic | Gemma 2 | Gemma 3 |
| --- | ---: | ---: | ---: | ---: |
| Carbon, Cloudflare | 3 | 126 | 7 | 5 |
| Hydrogen, Cloudflare | 3 | 98 | 12 | 11 |
| Hydrogen, independent experiment | 8 | 1,328 | 61 | 54 |
| Argon, Cloudflare | 4 | 176 | 17 | 33 |
| Argon, independent experiment | 7 | 1,388 | 70 | 57 |
| Neon, Cloudflare | 2 | 52 | 6 | 6 |

The scorer accepts complete, text-only responses tagged with the requested model version. It verifies a digest of the extracted request, response ID, timestamp, usage and visible text for each model page. Raw request bodies, generated replies and signatures are excluded from the distributed report. To reproduce it, point TOCOLO_LIBRARY at the release library and provision the Gemma 2, Gemma 3 and reconstructed Gemini 4 artifacts. The fetch option retrieves public documentation. Omit it to use saved pages offline. [Scorer](../../scripts/eval/score_gemini4.py)

```sh
python3 scripts/fetch_tokenizer.py gemini-4-neon --cache tokenizers
python3 scripts/fetch_tokenizer.py gemini-4-carbon --cache tokenizers
python3 scripts/fetch_tokenizer.py gemini-2.5-pro --cache tokenizers
git clone https://github.com/gnana70/gemini-4-hydrogen-tests sources/experiment
python3 scripts/eval/score_gemini4.py --cache tokenizers --experiment sources/experiment --sources sources/cloudflare --fetch --output results.json
```

## Qwen Max

Here `qwen-max` means the older [Qwen2.5-Max route](qwen-recount.md). For Qwen4 use `qwen4-max` for the hosted estimate or `Qwen/Qwen4-35B-A3B` for that checkpoint’s raw counts.

The DashScope SDK lists qwen-max in its supported local tokenizers and pins the SHA-256 of the Qwen-7B-Chat vocabulary. Tocolo reproduces the SDK's NFC normalization, ranked BPE pattern, 208 special-token spellings and packing of long input into windows of up to 100,000 Unicode scalars. A missing artifact falls back to the labeled generic estimate. The vocabulary is provisioned separately under the Qwen model license. The other Qwen routes retain their own model mappings. [SDK model list and vocabulary digest](https://github.com/dashscope/dashscope-sdk-python/blob/6ecd574b90d3e02a2de3710032616d956fe14733/dashscope/legacy_1x/tokenizers/tokenizer.py) · [SDK text encoder](https://github.com/dashscope/dashscope-sdk-python/blob/6ecd574b90d3e02a2de3710032616d956fe14733/dashscope/legacy_1x/tokenizers/qwen_tokenizer.py) · [Upstream vocabulary and terms](https://huggingface.co/Qwen/Qwen-7B-Chat/tree/93a65d34827a3cc269b727e67004743b723e2f83)

All 31 application prompts, 56 edge cases and 50 diagnostic strings matched DashScope 2.1.5 locally. On the application set the old generic estimator matched just one prompt and missed by up to 1,202 tokens. On the edge set it matched 24 and missed by up to 50. This verifies compatibility with the named SDK. Direct production counts for these inputs remain unavailable. [Application scores](../evidence/common-prompt-results.json) · [Edge scores](../evidence/tokenizer-edge-results.json) · [SDK comparison code](../../scripts/eval/compare_proxies.py)

## Long mathematical text and recorded Google SDK replies

Braintrust’s archive includes two consecutive parts of the same Gemini 4 Argon algebraic geometry textbook. Google reports the visible candidate tokens and accounts for the first part’s 1,587 thinking tokens separately. These replies test much longer mathematical text than the 50 shared diagnostics. [Pinned recording](https://github.com/braintrustdata/braintrust-sdk-python/blob/f626c6fd4e630ed544606f6db16c79650008cc8d/py/src/braintrust/integrations/google_genai/cassettes/latest/test_automatic_continuation.yaml)

| Visible reply | Google | Reconstructed Argon | Previous Gemma 3 | Generic |
| --- | ---: | ---: | ---: | ---: |
| First part, 93,073 characters | 31,181 | 31,283 | 31,023 | 33,683 |
| Continuation, 97,680 characters | 32,768 | 32,828 | 32,619 | 34,877 |

The reconstruction’s total absolute error was 162 across 63,949 reported tokens (0.25%). Both observations come from one conversation. The first request contained 35 locally counted text tokens and Google reported 64 input tokens. The next call repeated the exact user text with a continuation token. Google reported 32,828 input tokens on that call. Counting the visible user message alone cannot reproduce the continued context. [Per-response results](../evidence/gemini-sdk-archive.json)

The same scorer also re-encoded complete, single-text-part candidates from non-streaming requests on Gemini Flash Lite. On 2.5 Flash Lite it matched 14 of 17 distinct text-and-count pairs, missing the others by one token. On 3.5 Flash Lite it matched all three examples without Google Search grounding metadata. On six search-grounded replies it undercounted the service candidate total by 12–45 tokens. Those six receipts do not isolate a raw-text tokenization error from service-side processing of grounded replies. Repeated fixtures are grouped by full-text hash and reported count. [Individual observations and generic controls](../evidence/gemini-sdk-archive.json)

For 2.5 Flash Lite the latest audio fixture also contains one second of actual 16 kHz PCM and reports 32 audio tokens, matching the local estimate. Two older fixtures contain only a zero-frame WAV header alongside reported audio usage of 33. They are excluded from audio accuracy claims. [Audio payload hashes and lengths](../evidence/gemini-sdk-archive.json)

```sh
python scripts/eval/score_gemini_sdk_archive.py --repo ./braintrust-sdk-python --cache ./tokenizers --output ./gemini-sdk-archive.json
```

## The same prompts on twelve Gemini routes

A November 19 collection sent 36 English and Chinese challenges to Gemini 4 Argon, Carbon, Hydrogen and Neon on OpenRouter, selecting Google AI Studio, Vertex US and Vertex Global for each. All requests used low reasoning effort. Every one of the 36 message bodies had the same reported input count on all twelve routes. The 432 model/route/input observations represent **36 distinct prompts**. Of 442 attempts, six additional streams reported input usage before a retry and four had no saved stream. The six observed retry totals agreed. An independent English and Japanese reading corpus showed equal totals across the four models on 98/100 prompts. [Pinned public collection](https://github.com/Ikaleio/lm-detector-collections/releases/tag/archive-2026-12-05) · [Results and input hashes](../evidence/gemini-route-resample.json)

This provides a direct test of whether the local errors on these inputs came from provider routing. Changing routes left the counts unchanged. For Argon, Carbon and Hydrogen, the existing single-user estimate ran one token high on twelve prompts, six high on four, eight high on four and nine high on four. We also compared raw-token differences by matching the first prompt of each shape, then predicting the others with the resulting fixed offset. The table counts each prompt once.

| Raw counter | Exact on 23 other user prompts | Total absolute error | Exact on 11 other system-plus-user prompts | Total absolute error |
| --- | ---: | ---: | ---: | ---: |
| Gemini 4 reconstruction | 11 | 80 | 2 | 42 |
| Gemma 2 (current Neon proxy) | 11 | 106 | 2 | 77 |
| Gemma 3 | 12 | 82 | 2 | 65 |
| o200k_base | 7 | 261 | 1 | 183 |

The Gemini 4 reconstruction produced the smallest total error here. Gemma 2 performed better on the separate Neon poker holdout. Exact tokenizer identity and unseen-input accuracy remain open for Neon. [Neon poker comparison](../evidence/gemini4-vocabulary-results.json) · [Chapter-disjoint reading comparison](reading-validation.md)

To replay, provision the tokenizers for `gemini-4-argon`, `gemini-4-neon` and `gemini-2.5-pro`, set `TOCOLO_LIBRARY` to the compiled library, and install the zstd CLI. The fetch flag downloads the public archive. Later runs work offline.

```sh
python scripts/eval/score_gemini_route_resample.py --archives ./recordings --cache ./tokenizers --fetch --output ./gemini-route-resample.json
```
