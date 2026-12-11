# Comparing local text counts with public measurements

## Shared diagnostic prompts

All 152 identifiers in the original generic cohort received the same 50 UTF-8 strings from YFarmX AI Fingerprinting. These cover whitespace, digits, writing systems, emoji, code and structured data. YFarmX publishes the text behind each expandable sample and an estimated content-token count obtained by subtracting measured request overhead. We matched 59 catalog IDs to named measured routes. Of 2,950 possible comparisons, 2,938 had usable observations. Twenty-five IDs matched every available observation. A null hosted score means that this suite has no verified service measurement for the identifier. The report also compares 77 IDs against an independently invoked provider SDK or published checkpoint tokenizer. All 3,850 SDK and checkpoint comparisons matched. Twenty-five IDs have both references, giving 111 with at least one comparison on these exact strings. [Methodology](https://yfarmx.com/ai/models/methodology/) · [Route IDs, dates and digests](../../tests/fixtures/hosted_probe_sources.json) · [Counts and scores for all 152](../evidence/hosted-probe-results.json)

| Model | Previous exact matches | Current exact matches | Largest current error, tokens |
| --- | ---: | ---: | ---: |
| Qwen Plus | 13/50 | 50/50 | 0 |
| GLM-5.4 | 18/50 | 50/50 | 0 |
| Codestral 2508 | 10/50 | 50/50 | 0 |
| Sonar and Sonar Pro | 25/50 each | 48/50 each | 1 |
| Gemini 3.8 Flash | 8/50 | 48/50 | 1 |
| Qwen3.8 Omni Flash | 10/49 | 45/49 | 5 |
| Amazon Nova 2 Lite | 26/50 | 29/50 | 9 |
| Gemini 4 Argon | 3/50 | 38/50 | 6 |
| Grok 4.3 | 28/50 | 30/50 | 5 |
| Grok 4.5, 4.6 and 4.7 | 18/50 each | 26/50 each | 19 |

The baseline uses o200k_base on the same bytes. The scorer verifies each measurement vector, rejects source-flagged corrupt values and checks a GPT-4o control against all 50 local counts. The 47/49 figure for Qwen3.8 Omni Flash in the hosted comparison measures agreement between two services. The 45/49 above measures agreement between the local library and the target service. Neither comparison tests audio or images. The Qwen Plus alias can move between snapshots. These measurements describe the route on its recorded date. [Hosted control pairs](hosted-validation.md) · [Alibaba model versions](https://www.alibabacloud.com/help/en/model-studio/qwen-plus)

## Comparing identical prompt sets

For an equal-denominator comparison, the `common_hosted` section of the report uses the 38 strings with a usable service count on **every one of the 59 measured routes**. This gives 2,242 comparisons. Against the generic o200k_base counter, 55 routes reduced their total absolute error and four tied. Twenty-five matched all 38 counts. These diagnostic strings contributed to the development of some profiles, and several route IDs share the same backend. Independent workload results are reported separately. [Per-route baseline, matches, largest error and WAPE](../evidence/hosted-probe-results.json) · [Independent prose and code requests](proxy-coverage.md#shared-openrouter-requests)

| Model | Generic exact matches | Current exact matches | Current total absolute error |
| --- | ---: | ---: | ---: |
| GLM-5.4 | 13/38 | 38/38 | 0 |
| Qwen3.8-Max | 7/38 | 36/38 | 2 |
| Sonar Pro | 19/38 | 36/38 | 2 |
| Gemini 4 Argon | 2/38 | 29/38 | 23 |
| Nova 2 Lite | 17/38 | 21/38 | 35 |
| Grok 4.7 | 13/38 | 17/38 | 86 |

An independent application benchmark uses 60 shared tasks on ten routes, including six identifiers from the original cohort. Eight routes matched all 20 held-out prompts across three repetitions after fitting one request offset per route on the other 40 prompts. [Results, protocol and the Grok invoice discrepancy](openrouter-task-study.md)

## Partial reconstructions

On Grok 4.5 through 4.7, six diagnostic strings supported counting each fully qualified emoji cluster as one token. Two more exposed excess splits within box-drawing glyphs and styled mathematical letters and digits. Preserving existing merges and dropping those internal splits changed predictions from 27 to 17 and from 40 to 15 on those two strings, reproducing the observations. These eight selection strings are included in the 26/50 figure. Summed absolute error across the 50 prompts fell from 210 tokens with ordinary o200k_base to 130 with the emoji rule and 95 with both rules, per route.

On the independent 24-string Grok 4.7 fixed-prefix set, the additional rule changed one prediction from 18 to 16 against an observed delta of 13. The earlier emoji rule reproduced the family and flag probes. Exact agreement remains 10/24 and the maximum error is five. The long coding requests still had held-out errors as large as 1,052 tokens. Grok 4.3 uses a separately measured ASCII word rule. [Grok word boundaries](grok-words-and-remaining-models.md) · [Independent probe measurements](../evidence/differential-results.json) · [Long-request holdouts](../evidence/trace-results.json)

For Gemini 4 Argon, the generic estimate, Gemma 3 and the reconstructed vocabulary matched 3, 28 and 38 of the 50 diagnostic strings. Their total absolute errors were 253, 46 and 27 tokens. On the separate 24-string fixed-prefix set the reconstruction matched 17 deltas, up from 12 with Gemma 3, and the largest error fell from seven tokens to three. The vocabulary estimates content counts. For a single text-only Vertex user message, a separate operation includes the observed framing. [Gemini 4 comparison](gemini4-and-qwen.md#reconstructed-gemini-4-vocabulary) · [Fixed-prefix archive](https://github.com/majiayu000/stealthprint/tree/f0fad719bf9707ccc3706683bfd4143d108011c0)

The Nova v1 Lite, Micro and Pro archives give identical counts on all 50 strings. Three digit-only strings of lengths 9, 12 and 30 produced 10, 13 and 31. Lexcount counts one token per ASCII digit and applies o200k_base to each intervening span. The extra token in those three observations could depend on request framing. The raw estimator leaves it out. Ten predictions changed per model, including seven mixed inputs outside the three selection cases. All ten moved closer. Per-model total absolute error fell from 276 to 203, with 9/50 exact and a maximum error of 25. Separate longer Nova Pro examples still have residuals of 7, 86 and 17 tokens. Nova 2 Lite uses a separate measured Cohere Command A+ estimate. [Nova 2 verification](nova2-recordings.md) [Changed Nova predictions and independent request counts](../evidence/nova-results.json) · [Longer examples](proxy-coverage.md#comparisons-with-recorded-service-usage)

## Google embeddings

The local candidate for gemini-embedding-2 and gemini-embedding-001 uses Google's pinned Gemma 2 SentencePiece file. A multilingual benchmarking report observed a one-token offset between raw Gemma 2 counts and Google's countTokens results for embedding-2. It also found divergences for Gemma 3. A separate comparison found identical counts for embedding-001 and embedding-2 on 31 inputs and documented a difference between counting and embedding operations. Lexcount returns raw text counts. Callers who apply task or title prefixes should count the resulting strings. [Tokenizer file](https://github.com/google/gemma_pytorch/blob/33b652c465537c6158f9a472ea5700e5e770ad3f/tokenizer/tokenizer.model) · [Multilingual comparison](https://github.com/hakari-bench/hakari-bench/blob/8d8c8ee8d608086a0e897979af60e3878c4ccb76/docs/model_specific_benchmarking_notes.md) · [Embedding endpoint comparison](https://pedrovidigal.com/ai-operations/05-gemini-embedding-aggregation/)

We extracted the exact submitted text, including task prefixes, and the provider's reported input usage from three public test archives. For batches, the comparison sums the per-item counts. Gemma 2 matched all 12 distinct embedding-2 requests across 15 recordings. The generic estimator matched 11. The largest distinguishing example here was a seven-token baseline prediction for a Ruby sentence that the endpoint counted as eight. Both candidates matched the one available embedding-001 request. The underlying local implementation separately matched Python SentencePiece on all 87 application and edge inputs. The direct service sample is small and mostly English. [Requests and scores](../evidence/embedding-results.json) · [Pydantic AI](https://github.com/pydantic/pydantic-ai/tree/e2a2da21618b51f292955c0e2e4d4014f0b78177) · [RubyLLM](https://github.com/crmne/ruby_llm/tree/968f2a73b74e8f13c5e3ec08fb6e0bf07fe47661) · [llm-gemini](https://github.com/simonw/llm-gemini/tree/bb8987c66cb4a76787252ee068a2b60cfa515c35)

## Mistral Embed

Lexcount uses the v1 Mistral SentencePiece file for this December 2023 embedding model. The five audited Mistral SentencePiece versions have identical ordered ordinary entries (31,741), byte fallback entries (256) and normalization settings. They differ in their handling of literal marker text such as `[REFERENCE_DOC_19]`. The audit records file digests and marker counts. [Model card](https://docs.mistral.ai/models/mistral-embed) · [Versioned tokenizer files](https://github.com/mistralai/mistral-common/tree/6b5ca46f7324be39d0c1e9c011d641e39bc187fc/src/mistral_common/data) · [Vocabulary audit](../evidence/embedding-results.json)

Adding two tokens per embedded item reproduced all six distinct published request totals. Three RubyLLM requests established the candidate, two additional Traceloop requests and Mistral’s two-sentence example also fit. The previous generic estimate with the same allowance matched one of six. For example, the SDK cookbook reports 15 tokens for two strings whose raw counts sum to 11. The library returns the raw count. The six requests contain short English text and provide limited evidence about multilingual inputs, literal markers or long documents. [Mistral cookbook](https://github.com/mistralai/cookbook/blob/34edeec9f83c1e8ee155a7c2f7d8878c7f0d002b/mistral/embeddings/embeddings.ipynb) · [OpenLLMetry cassettes](https://github.com/traceloop/openllmetry/tree/b870d8afabc40dc804cbdf3601be73cd20d5db3b/packages/opentelemetry-instrumentation-mistralai/tests/cassettes/test_embeddings) · [Request-level counts](../evidence/embedding-results.json)

## Configuration aliases

Mistral identifies codestral-latest as Codestral 2508. Lexcount inherits that snapshot's estimate. The four GPT healthcare configurations inherit their named base model's estimate for caller-supplied text. OpenAI documents additional instructions and optional clinical search for these configurations. Provider-side instructions, search input and request overhead are outside the raw-text count. Direct hosted measurements for these four configurations remain unavailable in this evaluation. [Mistral model card](https://docs.mistral.ai/models/codestral-25-08) · [OpenAI healthcare configurations](https://help.openai.com/en/articles/20001656-healthcare-model-configurations-in-the-openai-api) · [All four IDs and base models](../../data/text_mappings.json)

## Reproduction

Build the release library, set LEXCOUNT_LIBRARY to its absolute path and provision the tokenizer cache as described in the cohort evaluation. Install the Python reference dependencies from the cohort instructions, plus PyYAML 6.0.4, sentencepiece 0.2.3, mistral-common 1.13.1 and protobuf 7.36.2 for the embedding scorer. The optional reference-sources argument uses the source directory prepared by compare_proxies.py and includes the additional SDK and checkpoint comparisons. The diagnostic fetch reads existing public measurements. Reuse the saved source directory and omit the fetch option for an offline replay. The embedding scorer reads the pinned Git objects directly from the five source checkouts. [Provisioning instructions](proxy-coverage.md) · [Diagnostic scorer](../../scripts/eval/score_hosted_probes.py) · [Embedding scorer](../../scripts/eval/score_embeddings.py)

```sh
python3 scripts/eval/score_hosted_probes.py --cache tokenizers --sources sources/diagnostics --reference-sources sources --fetch --output diagnostics.json
python3 scripts/eval/score_nova.py --diagnostics sources/diagnostics --study sources/nova-study --fetch --output nova.json
git clone https://github.com/pydantic/pydantic-ai sources/pydantic-ai
git clone https://github.com/crmne/ruby_llm sources/ruby_llm
git clone https://github.com/simonw/llm-gemini sources/llm-gemini
git clone https://github.com/traceloop/openllmetry sources/traceloop
git clone https://github.com/mistralai/cookbook sources/mistral-cookbook
python3 scripts/eval/score_embeddings.py --cache tokenizers --pydantic sources/pydantic-ai --ruby sources/ruby_llm --llm sources/llm-gemini --traceloop sources/traceloop --cookbook sources/mistral-cookbook --output embeddings.json
```
