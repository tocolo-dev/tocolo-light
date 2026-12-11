# Evaluating the 152 generic text estimates

Lexcount tracks the exact set of 152 identifiers that used the generic estimator in 1.1.0. One hundred and thirty-three select an external tokenizer when provisioned. Seven GPT IDs use a measured bundled encoding and four healthcare configurations inherit their base model’s estimate. Two deprecated Daybreak IDs inherit a documented GPT-5 encoding. Three Grok IDs use a partial reconstruction for emoji and selected symbols. Three first-generation Nova IDs use a partial digit rule. Grok 4.20 Multi-Agent inherits the partial single-agent estimator for visible text. The catalog includes both snapshots and aliases. [All model identifiers](../models.md) · [Frozen cohort](../../tests/fixtures/proxy_cohort.json) · [Mapping decisions and sources](../../data/text_mappings.json) [Candidate comparisons for Grok and Sonar](remaining-candidates.md)

| Evidence used to select a backend | IDs | Meaning |
| --- | ---: | --- |
| Provider publishes the tokenizer for this ID | 19 | Cohere's model-specific files are pinned to a Google Cloud Storage object generation and SHA-256. Strict exact mode accepts the installed file. |
| Published checkpoint or SDK reference | 58 | The code runs the corresponding tokenizer locally. Hosted routes can add their own processing or change revisions. |
| Inferred from recorded requests or documented base model | 37 | GLM-5.4, Qwen4-Max, Qwen3.7-Plus, MiniMax-M4, Gemini 3.5 Flash-Lite and Gemini 3.6, 3.7 and 3.8 Flash. Fifteen routes have published comparisons against a named control. Two Gemini embedding IDs use a measured Gemma 2 candidate, and Codestral’s alias inherits the 2508 estimate. Grok 4.20 Multi-Agent uses the single-agent estimate for its raw text. Qwen Plus Character has a provider token-ID table and reply measurements. [Hosted controls](hosted-validation.md) · [Embedding measurements](diagnostic-validation.md) |
| Bundled encoding matched recorded provider counts | 7 | GPT-6 Astra, Sol and Luna matched the original 31 Responses measurements. Separate archives support GPT-6.1 Sol and Terra and GPT-6.2 Sol and Astra. |
| Inherited bundled encoding | 6 | The four GPT healthcare configurations and two deprecated Daybreak aliases use their named base models’ raw-text estimates. |
| Partial reconstruction or measured proxy | 25 | Includes Nova 2 Lite, Sonar Reasoning Pro, Sonar Deep Research, the three Grok 4.3 and 4.20 word profiles, Grok 4.5–4.7, four Gemini 4 routes, Nova v1 Lite, Micro and Pro, Mistral Embed, three Qwen routes and the two floating Gemini Flash aliases. [Qwen and Gemini alias measurements](qwen-character-and-gemini-aliases.md) · [Gemini 4 measurements](gemini4-and-qwen.md) |
| Generic estimate | 0 | All 152 original identifiers now have an assigned model-specific method. |

Version 1.23.0 selects the Llama 3.3 tokenizer as a measured estimate for Sonar Reasoning Pro. [Raw-content replay across 72 historical service responses](sonar-history.md)

Version 1.12.1 uses a pinned Cohere tokenizer as a measured estimate for Nova 2 Lite. [Input differences and held-out replies](nova2-recordings.md)

Version 1.11.0 added a family estimate for Gemini Live and a measured candidate for Sonar Deep Research. [Source comparisons and the three remaining estimates](live-and-sonar.md)

Version 1.10.0 added partial reconstructions for three Grok chat routes. [New measurements and five remaining estimates](grok-words-and-remaining-models.md)

Version 1.9.0 covered eight Qwen specialist routes, three GLMs, two Gemini models, two Daybreak aliases and Magistral Medium. [Evidence and limits for all 16 changes and the eight remaining generic estimates](specialist-validation.md)

## Why the evaluation sizes differ

A case is one input in a particular evaluation. The 25,000-case Atlas run used 5,000 prompt records, including duplicates, rendered five ways. The 272-case Claude run combined two published code holdouts. The 31-case run used a smaller application suite with recorded counts for specific models. Each source covers a different workload and subset of models. Comparing their percentages directly would conflate model accuracy with the choice of inputs. For comparisons on identical inputs, use the two raw-input matrices below and the 50-string hosted diagnostic suite. For a matching hosted route, consult its independent service measurements. [Source breakdown and exact matches](reconstruction.md#held-out-and-independent-measurements)

## Same raw inputs for every model

The side-by-side table gives exact matches for the current and former generic estimators, with separate columns for checkpoint and hosted evidence. [Compare every model on the three shared suites](cohort-accuracy.md)

The first corpus contains 31 application prompts including prose, code, logs, multilingual text and long documents. A second corpus contains 56 edge cases including empty input, Unicode, whitespace and marker spellings. Every model received identical UTF-8 bytes, giving 13,224 local model/input comparisons across these two suites. A third 50-string suite adds 7,600 model/input comparisons. [Direct comparison with 59 hosted routes](diagnostic-validation.md) Each report includes individual counts and the former o200k_base baseline. A null reference means the public sources used here do not supply an independent target count for those bytes. [31-prompt report](../evidence/common-prompt-results.json) · [56-case report](../evidence/tokenizer-edge-results.json) · [Application prompt source](https://github.com/williamliu-ai/token-count-compare/tree/c66f57da4ba4f9980d3002a30a448fa6fac8e143) · [Edge case source](https://github.com/JesseRWeigel/token-counter/tree/06801df76ad7e63cecb144ecbf12b3150929a068)

All 77 IDs with a published tokenizer, SDK reference or corresponding checkpoint matched every reference count on both sets. These IDs share 33 distinct tokenizer methods. The references use the DashScope Python SDK, Hugging Face tokenizers, Python tiktoken configured from provider source, or Mistral's Tekken implementation. HF parity specifically checks integration and artifact selection across bindings to the same implementation. The 31-prompt corpus additionally contains independent service recordings for the three GPT-6 IDs. WAPE is the sum of absolute count errors divided by the sum of reference tokens. [Reference scorer](../../scripts/eval/compare_proxies.py)

| Model | Previous WAPE on 31 prompts | With corresponding tokenizer |
| --- | ---: | ---: |
| Qwen4-35B-A3B | 11.65% | 0% |
| Nemotron 3 Ultra 550B | 8.41% | 0% |
| DeepSeek Flash | 5.32% | 0% |
| Mistral Large 4 | 1.72% | 0% |
| MiniMax M3.1 Flash | 1.53% | 0% |
| GLM-5.3 Flash | 1.52% | 0% |
| Kimi K3.1 Pro | 1.18% | 0% |

## Comparisons with recorded service usage

Request totals include system text, framing and sometimes hidden context. For the following comparisons we fit one additive offset on the training requests for each model and candidate. The library returns only the count for the caller's text. The first eight hex digits of the SHA-256 of the user text, modulo three, select the holdout when the remainder is zero. Identical user text receives the same assignment across models. Held-out agreement tests predictions of recorded totals under this assumption. It cannot uniquely recover vocabulary, token boundaries or the absolute raw count.

Three public datasets contain reasoning prompts sent with a fixed system message per dataset. We deduplicated identical text and checked for conflicting counts. The modal training offset recovered all 46 held-out GLM-5.4 totals, all 83 Qwen4-Max totals and all 20 Kimi K3.1 Pro totals. Of the 69 user prompts shared by all three, 20 fell in the holdout. Each matched 20/20, compared with 14, 14 and 16 matches respectively for the old estimator with its own fitted offset. These prompts are short and predominantly English. Several candidate tokenizers tie on parts of this corpus. [Scores](../evidence/provider-usage-results.json) · [GLM records](https://huggingface.co/datasets/AJ-Gonzalez/glm-5.4-reasoning-145x/tree/92d72b08352378b68f436a27f1f61a38dbc1850b) · [Qwen records](https://huggingface.co/datasets/AJ-Gonzalez/qwen4-max-reasoning-250x/tree/5cd665c093f54824bf202f2240e0f6613c468c94) · [Kimi records](https://huggingface.co/datasets/AJ-Gonzalez/coder-kimi-k3.1-pro-lfm3/tree/bb642919eb59f90473d970c87058be623bfdef6f)

A second archive reports text-only first requests for coding, reasoning and long-context tasks. The scorer takes the original user string and recorded input usage from each pinned transcript. It fits the median training offset to minimize absolute error. The 12 routes share 25 distinct user inputs, seven in the holdout. The table uses the full available holdout for each route. Route mix, third-party infrastructure and provider-side formatting can affect these counts. The reports retain those residuals. [All route scores and shared subset](../evidence/trace-results.json) · [Source archive](https://github.com/tokenwaster/llm-testing-public/tree/0edab2520244ef34e1572959d0b3c1be335a46a4) · [Adapter usage field](https://github.com/tokenwaster/llm-testing-public/blob/0edab2520244ef34e1572959d0b3c1be335a46a4/harness/adapters.py)

| Route | Exact matches on holdout | Largest error | Previous WAPE | Current WAPE |
| --- | ---: | ---: | ---: | ---: |
| gemini-3.6-flash | 3/15 | 2 | 20.677% | 0.020% |
| gemini-3.7-flash | 11/15 | 1 | 20.709% | 0.006% |
| gemini-3.8-flash | 11/15 | 1 | 20.709% | 0.006% |
| glm-5.3-flash | 12/15 | 1 | 6.280% | 0.006% |
| grok-4.5 | 1/15 | 1,052 | 2.400% | 2.400% |
| grok-4.6 | 2/12 | 1,049 | 2.455% | 2.455% |
| grok-4.7 | 1/14 | 1,052 | 1.893% | 1.893% |
| kimi-k2.7-code | 10/13 | 1 | 0.755% | 0.013% |
| mistral-large-4 | 13/13 | 0 | 2.499% | 0.000% |
| nvidia/nemotron-3-ultra-550b-a55b | 13/13 | 0 | 25.544% | 0.000% |
| qwen3.7-plus | 11/14 | 1 | 20.649% | 0.005% |
| qwen3.8-max | 7/10 | 1 | 21.314% | 0.005% |

Grok 4.5–4.7 now have a partial reconstruction for emoji and selected symbols. Its counts on these long-context holdouts are unchanged. A candidate using the published Grok 2 vocabulary performed worse on these traces. The Codex CLI records contain variable context beyond the displayed message. Direct Responses records and reconstructed OpenRouter requests now provide separate evidence for four recent GPT IDs and MiniMax-M4. Gemini 4 Argon now uses a measured partial match. [Recent model measurements](frontier-validation.md) [Grok 2 conversion tested](https://huggingface.co/alvarobartt/grok-2-tokenizer/tree/3616abf9e105e26f992891af8853ba36238bd450) · [Catalog and outstanding models](../models.md)

A separate OpenRouter study also published three identical one-message inputs. It provides limited evidence for additional hosted IDs. The measured request counts below are in the order prose, TypeScript, and mixed text. The last column subtracts Lexcount's raw content count from each recorded request total. A consistent difference is compatible with fixed framing. With only three examples, it cannot establish tokenizer identity. [Measurements](https://github.com/victorsalmon/LLM-bench-data/blob/4333e4c9574df338aee99f4452596fdfd1f4cd4b/data/experiment-session5-raw.csv) · [Qwen measurements](https://github.com/victorsalmon/LLM-bench-data/blob/4333e4c9574df338aee99f4452596fdfd1f4cd4b/data/experiment-s5-expansion-raw.csv) · [Exact sample files](https://github.com/victorsalmon/LLM-bench-data/tree/4333e4c9574df338aee99f4452596fdfd1f4cd4b/data/samples)

| Hosted route | Recorded request totals | Request total minus local raw count |
| --- | --- | --- |
| Amazon Nova Pro v1 | 273, 750, 439 | 7, 86, 17 |
| Codestral 2508 | 277, 687, 433 | 3, 3, 4 |
| Sonar Pro | 269, 663, 421 | 0, 5, 1 |
| Grok 4.5 | 473, 946, 634 | 207, 284, 214 |
| Qwen3.7-Max | 279, 763, 433 | 10, 15, 11 |
| Qwen3.7-Plus | 279, 763, 433 | 10, 15, 11 |

Cohere Command A (March 2025) also matched all 25,000 published API counts in LLM Tokens Atlas, spanning 5,000 prompt records rendered five ways. The generic estimate had 6.54% WAPE. Atlas labels its Mistral Medium data as SDK-derived and the upstream mapping uses an older checkpoint. We excluded those rows from current hosted-model accuracy. The earlier 272-case Claude runs combine Rosetta and MultiPL-E holdouts. Those corpora and the 31-prompt provider recording contain different inputs and cover different models. [Atlas dataset](https://huggingface.co/datasets/faraa2m/llm-tokens-atlas/tree/902b42fd4a1fe70c82c3fdf4f276e392b1943bd1) · [Evaluation methods and reproduction](reconstruction.md)

Two previously pinned DeepSeek aliases also track their documented serving checkpoints in this release. The Flash alias now uses V4.1-Flash-1017 and the Pro alias uses V4-Pro-0813. These hosted aliases return estimate quality and strict mode rejects them. Applications that pin the original Hugging Face repository IDs retain strict raw-artifact counting. [Mapping evidence](../../data/text_mappings.json)

## Shared OpenRouter requests

The July 2026 archive contains 33 identifiable catalog routes with provider-derived input totals for each of three one-message requests. We compared the change in count from prose to TypeScript and from prose to mixed text. Subtracting the prose count cancels any framing shared by all three requests on a route. A router can still change preprocessing or add different context between requests. These comparisons measure the archived route and workload. [All 99 totals, predictions and excluded routes](../evidence/shared-request-results.json) · [Original runner](https://github.com/victorsalmon/LLM-bench-data/blob/6b66f0f980ed1afceeab85f392102b803ded3051/experiment-runner.ps1) · [Expansion runner](https://github.com/victorsalmon/LLM-bench-data/blob/ccc9976e3d79cb6548497518ec5ec6fa2b0b446f/scripts/run-s5-expansion.ps1)

Ten routes belonged to the original 152. Seven had lower combined absolute error with their current local counters. Grok 4.5 and Kimi K2.6 tied the generic estimate. Sonar Pro’s combined error rose from four to six tokens. The table gives the sum of absolute errors across the two changes. For example, Qwen3.7-Plus’s recorded increase from prose to code was 484 tokens. Its local counter predicted 479 and the generic counter predicted 396. [Per-route errors](../evidence/shared-request-results.json)

| Original-cohort route | Generic error (tokens) | Current error (tokens) |
| --- | ---: | ---: |
| Qwen3.7-Max and Qwen3.7-Plus, each | 88 | 6 |
| Cohere Command A | 112 | 8 |
| Codestral 2508 | 16 | 1 |
| Mistral Large 2512 and Nemotron 3 Ultra, each | 23 | 8 |
| Amazon Nova Pro v1 | 93 | 89 |
| Kimi K2.6 | 8 | 8 |
| Grok 4.5 | 84 | 84 |
| Sonar Pro | 4 | 6 |

The replay excludes failed calls, conflicting model labels, unmapped IDs and two OpenAI routes where the archive’s runner could substitute a local tokenizer when the provider omitted usage. The remaining comparisons use the UTF-8 files in the pinned Git tree. The CSV contains request totals and word counts. It does not include the transmitted bytes or identity of the underlying serving endpoint. [Sample files](https://github.com/victorsalmon/LLM-bench-data/tree/4333e4c9574df338aee99f4452596fdfd1f4cd4b/data/samples)

```sh
git clone https://github.com/victorsalmon/LLM-bench-data.git
python scripts/eval/score_shared_requests.py --repo ./LLM-bench-data --cache ./tokenizers --output ./shared-request-results.json
```

## Local performance

On an Apple M5 Max, one optimized single-threaded run with files already on disk measured the following latencies on mixed English, Chinese and Rust source. The warm measurements reuse one counter. The preparation time includes checksum verification and the first count. [Benchmark source](../../examples/throughput.rs)

| Model | Prepare and first count | Warm 73 bytes | Warm 74,752 bytes |
| --- | ---: | ---: | ---: |
| Kimi K3.1 Pro | 44.2 ms | 2.69 µs | 2.26 ms |
| Qwen4-Max | 70.7 ms | 2.33 µs | 2.19 ms |
| Mistral Large 4 | 112.3 ms | 2.16 µs | 2.07 ms |
| Cohere Command A | 242.4 ms | 17.39 µs | 15.38 ms |

## Reproduce locally

Build from the repository root. Install the Python reference libraries in an evaluation environment. Set the shared library path for the host (.dylib on macOS, .so on Linux, .dll on Windows), or install the matching native wheel. Provisioning obtains pinned public data. A gated upstream file may require a separately authorized local copy installed with the fetch script's file option. With a populated cache and source directory, omit the fetch flag to repeat every comparison offline.

```sh
cargo build --locked --release --features ffi,parallel --lib
export LEXCOUNT_LIBRARY="$PWD/target/release/liblexcount.dylib"
python3 -m pip install tokenizers==0.22.2 tiktoken==0.14.0 mistral-common==1.13.1 dashscope==2.1.5 blobfile
python3 scripts/eval/compare_proxies.py --cache tokenizers --sources sources --fetch --output common.json
python3 scripts/eval/compare_proxies.py --cache tokenizers --sources sources --fetch --corpus tokenizer_edges --output edges.json
python3 scripts/eval/score_public_usage.py --cache tokenizers --sources sources --fetch --output usage.json
python3 scripts/eval/score_traces.py --cache tokenizers --sources sources/traces --fetch --output traces.json
```
