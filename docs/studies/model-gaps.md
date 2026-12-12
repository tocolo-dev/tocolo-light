# Model coverage priorities

Updated December 12, 2026 against the [model inventory](../models.md), [Artificial Analysis releases](https://artificialanalysis.ai/models/releases) and [models.dev](https://models.dev/). This is a dated check of particular models. A local tokenizer can match a published checkpoint while a provider adds prompts, special tokens or preprocessing.

## Recent text models

**45 of 51** scored [Artificial Analysis](https://artificialanalysis.ai/leaderboards/models) releases dated September 12 through December 12, 2026 had a local counter. These are the 51 recent releases among the 78 with a visible score in the December 12 capture. We used the release date listed by the benchmark, kept distinct sizes and versions, and counted a release once across providers and reasoning settings. This is a sample of text models. Embeddings and speech need separate comparisons.

| Selection within the period | Local counter | Exact raw text on the selected ID with files installed | Also available for an OpenRouter check |
| --- | ---: | ---: | ---: |
| First 10 | 10/10 | 0 | 10 |
| First 25, including ties at the cutoff | 25/27 | 6 | 25 |
| Outside Anthropic, Google and OpenAI | 33/39 | 19 | 28 |
| All scored releases | 45/51 | 19 | 40 |

The 45 include at least one model from 26 of 30 creators. [Exact raw text](../coverage.md) describes the tokenizer input. A hosted service may add instructions or render a different prompt. Of the 40 eligible for [gateway verification](../live-verification.md), seven had exact local request counts on both smoke inputs. No new hosted usage was measured in this comparison.

**22 of 51 have an exact raw tokenizer if you can choose the checkpoint.** The table uses the ID selected for each route. To get exact raw counts for three more releases, use [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26), [MiniMaxAI/MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041) or [mistralai/Mistral-Large-4-1T-A52B](https://mistral.ai/news/mistral-large-4-oss/). Their hosted IDs remain estimates.

For five supported releases the snapshot had no matching gateway route. Use the publisher's checkpoint for [Agnes 2.5 Pro Theta](https://huggingface.co/Agnes-AI/Agnes-2.5-Pro-Theta/tree/6c06a374dd7f0b0ce254544aebadcf0a4f992b7c), Nanbeige 4.3 (3B and 33B), MiniCPM5 or [LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B/tree/2c4698d322e04fd09df81e41d9a21dbe88b438ea). The [hosted Agnes ID](https://www.agnes-ai.com/en/docs/pricing) is an estimate.

**For integration planning, start with Quasar.** Of the six gaps, only CompactifAI's Quasar had a documented inference API we could identify. The other five stay in the ranking because availability can change. This leaves 46 releases with a gateway listing (40), a separate publisher checkpoint (five) or a documented direct API (one more). Tocolo has a local counter for 45 of these. The groups count each release once, in that order. Access and usage reporting still need to be checked with the chosen provider.

| Release without a counter | Evidence needed |
| --- | --- |
| [Quasar 1.2 358B](https://docs.compactif.ai/models/quasar_1_2_358b) | Compare attributable input counts from `quasar-1-2-358b` before choosing a tokenizer. Its GLM ancestry alone leaves the tokenizer and framing uncertain. |
| [Muse Wonder Full](https://dev.meta.ai/docs/muse-wonder) | Meta offers Full only in Muse Code. Maximum reasoning effort on `muse-wonder-1.0` still selects ordinary Wonder. |
| [Beam 2.0 pre-RL](https://artificialanalysis.ai/models/reflection-beam-2-0-pre-rl-checkpoint) | Obtain evidence specific to this checkpoint. Beam 1.0 and the [Beam 2 base model](https://reflection.ai/blog/pretraining-beam2) are separate releases. |
| [Nex N3-Flash-Preview](https://artificialanalysis.ai/models/nex-n3-flash-preview) | Verify the preview variant. The [266B base checkpoint](https://huggingface.co/nex-agi/Nex-N3-266B-Base/tree/483262ce54287000e00556569d61ef7f62586b74) has its own counter. |
| [JoyAI-VL-Preview](https://artificialanalysis.ai/models/joyai-vl) | The [open 8B interaction model](https://huggingface.co/jdopensource/JoyAI-VL-Interaction-Preview) cannot establish the 284B model's counts. |
| [JT-4.1 Flash 236B A21B](https://artificialanalysis.ai/models/jt-4-1-flash-236b-a21b) | Find a verified API identity or the publisher's tokenizer for this size. |

The leaderboard also listed releases without a score. For example, [MAI Code 2.1](https://artificialanalysis.ai/models/mai-code-2-1) appears on [WebDev Arena](https://arena.ai/leaderboard/code/webdev). A coding product can insert context and tools before the model sees the user's text. Keep these releases visible in a separate review until there is an identifiable input contract.

Other recent additions outside this scored set include [Ripple 65B Preview](https://huggingface.co/ricursiveAI/Ripple-65B-Preview/tree/d58dbcf43344e27494a40cec6727e180450f4a6b), [LingSante 3.1 Air VL](https://huggingface.co/inclusionAI/LingSante-3.1-air-VL/tree/1f398c937d6069994a156689636832c47d8c09be), and [Smaug-Nemotron 3.5](microsoft-and-nvidia.md#when-dimensions-matter). Ripple and LingSante support raw text and the default single-user string. For Ripple the [checkpoint](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) advertises 1,048,576 tokens. A specific gateway can expose less.

## Recent retrieval models

We also checked the top ten on six [MTEB leaderboards](https://huggingface.co/spaces/mteb/leaderboard) for the same release dates. Four entries qualified. All four have exact raw counters with the checkpoint files installed.

| Benchmark | Recent entries in the top ten |
| --- | --- |
| MTEB English v2 | OpenSearch Neural Embed v1 (6) |
| ViDoRe v3 | VultronRetrieverPrime Qwen3.5 8B v2 (1), ColQwen3.5 4.5B v4 (2), Perplexity Embed v2 Late 9B (6) |
| MTEB Korean v2, MTEB Multilingual v2, MIEB Multilingual and RTEB English beta | No entries dated within this window |

We also added `NGA-KR/ko-embed-midm` (11 on the Korean table) and [EmbeddingGemma 2](../multimodal.md#short-text-windows). Check the [query and document instructions](../multimodal.md#visual-retrieval-queries) before budgeting a retrieval request. An exact text count alone says nothing about a page image or a prompt added by a client.

Five of the ten busiest [OpenRouter rerankers](https://openrouter.ai/rankings/rerank) in the week ending December 11 have [local pair counts](../application.md#reranking). They are Qwen3 Reranker 8B and the four Voyage 2.5 and 3 variants. The other five were Cohere models. For these, separate [chunking and truncation](https://docs.cohere.com/docs/reranking-best-practices) from billed search units. The live planner covers chat and embedding requests only.

## December release check

The 13 December entries visible on Artificial Analysis at review time fall into three groups. Each model counts once regardless of effort setting, provider or gateway spelling.

| Evidence available in Tocolo | Models |
| --- | --- |
| Exact raw text with the installed checkpoint artifact | Amazon Ergo, Qwen4 35B A3B, Nanbeige4.3-3B, Ling 3.2 Flash, MiniCPM5-15B-A2.5B, Solar Mini 4.5 |
| Estimate only | GPT-6.3 Astra, MiniMax M4, GLM-5.4, [Muse Ember 1.1](https://research.meta.ai/blog/muse-ember-1-1) |
| No specific entry verified | [Nex N3-Flash-Preview](https://artificialanalysis.ai/models/nex-n3-flash-preview), [Beam 2.0 pre-RL](https://artificialanalysis.ai/models/reflection-beam-2-0-pre-rl-checkpoint), [MAI Code 2.1](https://artificialanalysis.ai/models/mai-code-2-1) |

Exact entries refer to `Amazon-FMR/Ergo`, `Qwen/Qwen4-35B-A3B` and the pinned IDs below. Release month on a leaderboard can differ from a catalog date. Keep `meta/muse-ember-1.1` separate from `meta/muse-ember`. Seek a versioned tokenizer or attributable counts for each missing model before selecting a backend.

### Evidence for estimates

- **GPT-6 Healthcare.** The [December 11 announcement](https://developers.openai.com/api/docs/changelog) covers the Luna, Terra and Astra 6.3 configurations for eligible Responses API users. Tocolo estimates visible text with the corresponding base encoding. It cannot see service instructions or retrieved results. For these three IDs, limits and media counts remain unknown. [Standard pricing](https://developers.openai.com/api/docs/pricing#healthcare-model-configurations) uses the 30-minute cache write rate and switches tiers above 272,000 total input tokens. Check the promotional rates before using them beyond December 31, 2026.

- **GPT-6.3 Astra.** [OpenAI's model page](https://developers.openai.com/api/docs/models/gpt-6.3-astra) specifies a 1,050,000-token window and 128,000-token output cap. The [tiktoken registry reviewed](https://github.com/openai/tiktoken/blob/212b893ba940cba53476851103d2e5c1d0020c6e/tiktoken/model.py) has no GPT-6.3 mapping. In an [OpenRouter Responses archive](https://github.com/Ikaleio/lm-detector-collections/releases/tag/gpt-6.3-astra-openrouter-openai-low-20261212), ordinary `o200k_base` plus six tokens matched 24 single-user requests and six held-out requests at low reasoning effort. With instructions and a user message the raw sum required ten extra tokens on all 12 samples. The generic multi-field estimate was one high.
- **Muse Ember 1.1.** In an [OpenRouter Chat archive](https://github.com/Ikaleio/lm-detector-collections/releases/tag/muse-ember-1.1-openrouter-meta-low-20261209) from Meta at low effort, the Maverick tokenizer plus eight matched the 24 single-user requests and six held-out requests. The 12 system-and-user requests needed twelve extra tokens. The generic Chat estimate was one low. A second vocabulary tied on these samples. The installed reference and measured offsets remain estimates.
- **MiniMax M4.** With the M3.1 Flash tokenizer, [plain chat](route-framing.md) matched 24/24 user inputs at +198 tokens. A [different two-message route](frontier-validation.md#archived-multi-message-requests) matched 17/17 held-out requests at +192. Another vocabulary fit that workload, too. Neither offset establishes an exact raw tokenizer.
- **GLM-5.4.** The GLM-5.3 tokenizer matched [50/50 diagnostic counts](diagnostic-validation.md#shared-diagnostic-prompts). The [Z.ai Coding Plan Responses archive](route-framing.md#responses-endpoints) gave +12 for 24/24 single-user requests. A separate [two-message archive](frontier-validation.md#archived-multi-message-requests) matched 14/18 held-out requests. Keep the endpoint and request shape with each measurement.

## Checkpoint profiles

The six generation and sixteen embedding additions below count the literal string passed to `text`. Install the tokenizer for the exact ID, then use strict mode. Their [artifact pins](../../data/artifacts.json) identify immutable revisions, file lengths, SHA-256 digests and license labels. No checkpoint code or weights are required. The [Korean study](korean-tokenizers.md) covers the seven additional generation pins in this change.

### Generation

| Checkpoint | Context positions | Raw count convention |
| --- | ---: | --- |
| [inclusionAI/Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash/tree/e3042e5f03c61d012b1574a0956bb03b16f464fc) | 262,144 | The [text config](https://huggingface.co/inclusionAI/Ling-3.2-flash/blob/e3042e5f03c61d012b1574a0956bb03b16f464fc/config.json) supplies this cap. The card advertises 1M. The same tokenizer bytes as Ling 3.2 Air do not establish image or video costs. |
| [inclusionAI/LingSante-3.1-flash](https://huggingface.co/inclusionAI/LingSante-3.1-flash/tree/7a6274439e29a425e62f0189dee2b4068ced0301) | 262,144 | Use the [config](https://huggingface.co/inclusionAI/LingSante-3.1-flash/blob/7a6274439e29a425e62f0189dee2b4068ced0301/config.json) for the default deployment. The card also advertises 1M. Both Ling templates default to thinking on. |
| [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12) | 524,288 | Follow `tokenizer.json`, including literal added tokens. Automatic BOS is excluded. |
| [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/tree/7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6) | 524,288 | The [chat template](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/blob/7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6/chat_template.jinja) changes the assistant prefix when thinking is explicitly disabled. Pass the rendered text for either mode. |
| [`solar-mini-4-5`](https://console.upstage.ai/docs/models/solar-mini-4-5) | 524,288 | [Mini 4.5 tokenizer](https://huggingface.co/upstage/solar-mini-4-5-tokenizer/tree/cf22fe839160eb37f2108a38483331bffc85fcab) for the alias pointing at `solar-mini-4-5-261203`. |
| [`solar-pro-4`](https://console.upstage.ai/docs/models/solar-pro-4) | 524,288 | [Pro 4 tokenizer](https://huggingface.co/upstage/solar-pro4-tokenizer/tree/78b2fd7a08215aa7f0b3b1d536c5cdc1ca3346ac) for the alias pointing at `solar-pro-4-260806`. |

[Upstage's token counting guide](https://console.upstage.ai/docs/guides/counting-tokens) maps the two API aliases to their own files. Use the alias printed in the table. The Pro 4 file is byte-identical to Solar Open2's, while the Mini 4.5 file has a distinct digest. The aliases have a 131,072-token output cap. These published tokenizers count raw input. They omit chat formatting, instructions and tools.

**Nanbeige has two tokenization paths.** Bare SentencePiece 0.2.3 using the companion `tokenizer.model` differed from Hugging Face Tokenizers 0.22.2 using `tokenizer.json` on 111 of 249 strings. For example, `お誕生日おめでとう` takes 10 tokens with SentencePiece and 11 with JSON. The literal `<|im_start|>` takes six and one respectively. The catalog targets JSON. For the bare alternative, use a [custom tokenizer](../application.md) with the actual model file.

### Embedding input budgets

The raw limit applies to **one sequence including any caller-supplied task instructions**. It reserves the automatic single-sequence special tokens reported by the pinned tokenizer. Include instructions such as `query: ` and `passage: ` when you count the text. Reserve any extra application template separately. OpenEmbed and [Jina v4](../multimodal.md#jina-embeddings-v4) also have verified image rules.

| Pinned checkpoints | Window | Maximum raw tokens | Basis |
| --- | ---: | ---: | --- |
| [BGE base v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a), [E5 base v2](https://huggingface.co/intfloat/e5-base-v2/tree/f52bf8ec8c7124536f0efb74aca902b2995e5bcd), [E5 small v2](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52), [mxbai large v1](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1/tree/b33106f585b9ce46904ad7443a3b52b7a63e231c) | 512 | 510 | Reserve `[CLS]` and `[SEP]`. |
| [GTE base](https://huggingface.co/thenlper/gte-base/blob/c078288308d8dee004ab72c6191778064285ec0c/sentence_bert_config.json) and [large](https://huggingface.co/thenlper/gte-large/blob/4bef63f39fcc5e2d6b0aae83089f307af4970164/sentence_bert_config.json) | 512 | 510 | The two revisions share a WordPiece tokenizer. Both add `[CLS]` and `[SEP]`. |
| [Paraphrase MiniLM L6 v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2/blob/c9a2bfebc254878aee8c3aca9e6844d5bbb102d1/sentence_bert_config.json) | 128 | 126 | Use the sentence encoder's limit. The underlying tokenizer and the OpenRouter listing both allow 512. Reserve two boundary tokens. |
| [Multilingual E5 base](https://huggingface.co/intfloat/multilingual-e5-base/tree/d128750597153bb5987e10b1c3493a34e5a4502a), [small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3), [large instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct/tree/274baa43b0e13e37fafa6428dbc7938e62e5c439), [Nomic text v2 MoE](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe/tree/1066b6599d099fbb93dfcb64f9c37a7c9e503e85) | 512 | 510 | Reserve `<s>` and `</s>`. |
| [Nomic text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/tree/e9b6763023c676ca8431644204f50c2b100d9aab) | 8,192 | 8,190 | The [sentence encoder](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/blob/e9b6763023c676ca8431644204f50c2b100d9aab/sentence_bert_config.json) uses 8,192. Enable context scaling as described in the card for deployments beyond 2,048. |
| [Jina v3](https://huggingface.co/jinaai/jina-embeddings-v3/tree/ab036b023d30b4d1138c4c3bfa9f0c445ab455d6), [NVIDIA Llama Nemotron Embed 1B v2](https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2/tree/113abe4acafa848e77ead9c0623205e511932348) | 8,192 | 8,190 and 8,191 | Jina adds two boundary tokens. NVIDIA adds BOS. The [NVIDIA prompts](https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2/blob/113abe4acafa848e77ead9c0623205e511932348/config_sentence_transformers.json) count separately. |
| [Jina v4](https://huggingface.co/jinaai/jina-embeddings-v4/tree/853c867b65b749f3c3c72a06868140d842e04f06) | 32,768 | 32,768 | No automatic special tokens in the raw file. Include the processor's actual text wrapper. See the corrected Qwen Research License on the card. |
| OpenEmbed [0.8B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/tree/e55035dd7ef8364386ed7a1a256cd1db06e720ed), [2B](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B/tree/1bf57506842c25c825e055b9cfea628cdf4db490), [4B](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B/tree/6a63c585670cfe198e4aa69ff0288c1468863189), [9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B/tree/ff30290a535c846b939f8c1a63c643b1c5d2e7e2) | 262,144 | 262,143 | The text configuration sets an upper bound. Reserve the appended `<embedding>` token. A smaller serving limit may apply. |

The four OpenEmbed revisions publish identical tokenizer bytes. Each normalizes line endings with a regex replacement followed by NFC. For example, a trailing newline disappears, and a run of newlines between two words becomes one. Raw counting excludes the automatic `<embedding>` suffix. A literal suffix already present in the input counts once. The [model card](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/blob/e55035dd7ef8364386ed7a1a256cd1db06e720ed/README.md) distinguishes the Apache-2.0 tokenizer and processor from the CC BY-NC 4.0 weights.

### Verification and next steps

Each of the 29 new catalog entries matched Hugging Face Tokenizers 0.22.2 on 249 [verification strings](../../scripts/verification/oracles.py) with seed 612455. The 7,221 pairs cover 21 distinct tokenizer files. Disable padding, truncation and automatic special tokens for raw comparisons. The [checkpoint tests](../../tests/counts.rs) also check literal markers, blank lines and input limits. File sharing across repositories reduces download size but cannot establish shared processed input limits.

The OpenEmbed normalizer uses the regex `\n$` before NFC. Python Tokenizers 0.22.2 treats `$` as a line end. The optional Rust reference with fancy-regex treats it as the end of the input. On the [mixed CRLF and blank-line fixture](../../tests/counts.rs), the same unmodified tokenizer file produces 30 and 31 tokens respectively. Tocolo follows the Python result. The [Rust comparison](../../src/backends/hf_bpe.rs) checks both counts explicitly.

### OpenEmbed processor

The [default template](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/blob/e55035dd7ef8364386ed7a1a256cd1db06e720ed/chat_template.jinja) adds a user turn and pooling marker. Transformers 5.23.0 also selects NFC alone in place of the raw tokenizer’s regex and NFC. For example, `a\n\nb\n` has three raw tokens and nine processed positions. Adding a fixed five tokens would undercount it. `profile_request` and `compare_request` check the processed total against the full window so the pooling marker counts once. The request remains an estimate for other processor versions or serving configurations.

We checked 21 [raw and processed pairs](../../tests/fixtures/open_embed.json) per checkpoint using Python Tokenizers 0.23.2 and Transformers 5.23.0. The processor used blank RGB images and the sum of the attention mask before padding or truncation. The regular verification suite checks the stored pairs, 108 grid counts and eight expected rejections across the four pinned processors. See [embedding input conventions](../multimodal.md#embedding-processors) for the supported shapes.

To regenerate the reference counts independently, run `python3 scripts/eval/verify_checkpoint_inputs.py` after the [verification setup](../../verification/README.md) populates `target/verification/assets` and `target/verification/references`. Use a separate environment with `transformers==5.23.0`, `tokenizers==0.23.2`, `torch==2.8.0`, `torchvision==0.23.0`, `pillow==13.0.0` and `jinja2==3.1.6`. The offline script verifies the OpenEmbed fixture against the 0.8B processor and [27 Qwen3-VL pairs](../../tests/fixtures/qwen_vl_embedding.json) against the 2B processor with `add_generation_prompt=True`. Each Qwen3-VL embedding checkpoint replays those pairs. The reference uses the checkpoint image settings documented in [embedding processors](../multimodal.md#embedding-processors). It needs neither the Rust library nor model weights.

### Remaining gaps

See [Korean checkpoint prompts](korean-tokenizers.md#checkpoint-prompts) for KURE-v3 and A.X. Keep KURE-v2's [unknown input limit](korean-tokenizers.md#embedding-limits) until query expansion and document truncation have separate fixtures. For [speech candidates](https://artificialanalysis.ai/speech-to-text/non-streaming/) such as MAI-Transcribe, require documented billing units or reproducible processor evidence. Latency, hourly rates and word error rates cannot determine token counts.

## Text retrieval and Qwen checkpoints

The December 12 review added 14 IDs. Each pinned `tokenizer.json` matched a file already in the cache byte for byte. Across these IDs, all 3,486 raw counts matched Hugging Face Tokenizers 0.22.2 on the [249 verification strings](../../scripts/verification/oracles.py) with seed 612455, padding and truncation disabled, and `add_special_tokens=false`. These checks cover raw text. Hosted prompt formatting and billed usage remain unverified.

| IDs | Raw input budget | Basis |
| --- | ---: | --- |
| `voyage-3`, `voyage-3-large`, `voyage-3.5`, `voyage-3.5-lite`, `voyage-4`, `voyage-4-large`, `voyage-4-lite`, `voyage-code-3`, `voyage-code-4` | 32,000 | [Voyage](https://docs.voyageai.com/docs/embeddings) specifies this limit per input. Batch limits vary. Include the query or document prefix when using `input_type`. |
| `MongoDB/voyage-4-nano` | 32,768 | The open checkpoint's [Sentence Transformers configuration](https://huggingface.co/MongoDB/voyage-4-nano/blob/587d8d6dcaec029a9779c2098d6af020e4a07c01/sentence_bert_config.json) allows 32,768 positions. Voyage lists 32,000. Include any [retrieval prompt](https://huggingface.co/MongoDB/voyage-4-nano/blob/587d8d6dcaec029a9779c2098d6af020e4a07c01/config_sentence_transformers.json) in the string. |
| `Alibaba-NLP/gte-multilingual-base` | 8,190 | The [8,192-position configuration](https://huggingface.co/Alibaba-NLP/gte-multilingual-base/blob/6dde5e2ebcac02a5459a3cf310346901fa1dc8ff/sentence_bert_config.json) leaves two positions for `<s>` and `</s>`. |
| `sentence-transformers/all-MiniLM-L12-v2` | 126 | The [pinned Sentence Transformers configuration](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/blob/a50ef00143b4d5391434df20ae11632588ac25be/sentence_bert_config.json) sets 128 positions including `[CLS]` and `[SEP]`. The [model card](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/blob/a50ef00143b4d5391434df20ae11632588ac25be/README.md) describes truncation at 256. |
| `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-4B-Thinking-2507` | 262,144 | The [Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/config.json) and [Thinking](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/blob/768f209d9ea81521153ed38c47d515654e938aea/config.json) checkpoints share a native context size. Reserve space for the rendered conversation and generated output. |

Voyage [publishes tokenizers by model ID](https://docs.voyageai.com/docs/tokenization). `voyage-3` uses the same tokenizer as `voyage-multimodal-3`. The other nine Voyage additions match `voyage-multimodal-3.5`. The [pool test](../../tests/model_additions.rs) distinguishes the two tokenizers while checking that the text-only routes reject images. `voyage-3-lite` has a distinct file and needs separate verification.

The case-insensitive resolver already maps `Qwen/Qwen3.6-35B-A3B` and `Qwen/Qwen3.5-122B-A10B` to Alibaba estimates. Registering those spellings as exact checkpoints would also change hosted routes such as `openrouter/qwen/qwen3.6-35b-a3b`, losing their media rules and pricing. Keep those routes intact until callers can select a checkpoint explicitly.

## Additional checkpoint coverage

The December 12 [OpenRouter review](../live-verification.md) identified eleven more generation and reasoning checkpoints. A separate retrieval review added four embeddings and four rerankers. The 19 upstream `tokenizer.json` files matched nine existing cache entries byte for byte. The [artifact registry](../../data/artifacts.json) pins the individual revisions and SHA-256 digests. The [Qwen3-VL reference counts](../../tests/fixtures/vectors.json) come from the [8B checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/tokenizer.json) with no padding, truncation or automatic tokens.

All 4,731 raw counts (19 × 249 [verification strings](../../scripts/verification/oracles.py), seed 612455) agreed with both Hugging Face Tokenizers 0.22.2 and 0.23.2. These are repeated checks of shared vocabularies. They establish neither gateway routing nor provider billing. The new entries cover raw text only. The [alias regression](../../tests/alias_capabilities.rs) keeps existing image rules on the specific hosted routes where they were reviewed.

| Checkpoints | Input guidance |
| --- | --- |
| Qwen3 Instruct-2507 30B and 235B, Qwen3-Next 80B Instruct, Qwen3-VL Instruct 8B, 30B and 235B | Use the native [text](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) and [VL](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/blob/9c4b90e1e4ba969fd3b5378b57d966d725f1b86c/config.json) context of 262,144 before context extension. |
| DeepSeek V4 Flash 0731, [Vision Exp](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/config.json), V4.1 Flash and Xiaomi MiMo V2.6 Flash MOPD | The [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) and [MiMo](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/a4e75e0c97f418be3bca40d6371c3a09638c0b94/config.json) checkpoints specify 1,048,576 positions. |
| DeepSeek R1 0528 and V3 0324 | Use the 131,072 limit in the [R1](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528/blob/4236a6af538feda4548eca9ab308586007567f52/tokenizer_config.json) and [V3](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324/blob/e9b33add76883f293d6bf61f6bd89b497e80e335/tokenizer_config.json) tokenizer configurations. |
| [Nomic Embed Text v1](https://huggingface.co/nomic-ai/nomic-embed-text-v1/tree/3ac47f125a41961d13b397d0332866be2f9152e1) | Reserve two of 8,192 positions for `[CLS]` and `[SEP]`. Include the task prefix in the 8,190-token input. For the Transformers example, enable context scaling above 2,048 as described on the model card. |
| [GTE-Qwen2 Instruct 1.5B and 7B](https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct/blob/a8d08b36ada9cacfe34c4d6f80957772a025daf2/README.md) | Tocolo uses a conservative 32,000 raw tokens including any query instruction. The [tokenizer configuration](https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct/blob/a8d08b36ada9cacfe34c4d6f80957772a025daf2/tokenizer_config.json) allows 32,768 and the [custom tokenizer](https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct/blob/a8d08b36ada9cacfe34c4d6f80957772a025daf2/tokenization_qwen.py#L245-L263) appends one `<\|endoftext\|>`. With the example’s 8,192-position truncation, allow 8,191 raw tokens. |
| [Jina Embeddings v5 Text Small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small/blob/dd76d535f5447ca3897a9c893fb1e612ead98192/README.md) | Count the [default prefix](https://huggingface.co/jinaai/jina-embeddings-v5-text-small/blob/dd76d535f5447ca3897a9c893fb1e612ead98192/config_sentence_transformers.json) and text together within 32,768 tokens. Use `Document: ` by default or `Query: ` for retrieval queries, including the trailing space. Check the upstream CC BY-NC 4.0 terms before use. |
| [MS MARCO MiniLM v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/blob/233902d25c440f23af6f7d6e94d2946bac0bee0a/config.json) with 2, 4, 6 or 12 layers | For the default BERT pair, count query and document separately and add three positions for `[CLS] query [SEP] document [SEP]`. The combined limit is 512. A single raw count omits pair framing. |

## Checkpoint and deployment differences

- Qwen3.8 [2.4T](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/README.md) and [27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/README.md) default to 262,144 positions. Longer contexts require a deployment change. The hosted `qwen3.8-max` and `qwen3.8-flash` IDs keep their million-token limits.
- [KT Mi:dm K 3.0 Pro](kt-midm.md) uses a candidate selected from public prompt lengths. A match on those prompts leaves multiple tokenizers possible. Use the 2.0 checkpoint IDs only when running 2.0.
- [Snowflake Arctic Embed L v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0/tree/ac6544c8a46e00af67e330e85a9028c66b8cfd9a) illustrates why a saved file can disagree with a running application. Transformers 5.23 added a whitespace split, changing 1,025 of 3,112 counts, including 29 of 128 Korean examples. For `은 ` with a trailing space the count fell from three to two. [Exporting the configured backend](korean-tokenizers.md#match-the-tokenizer-your-application-uses) reproduced all 3,112.
- [Granite Embedding 97M Multilingual R2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2/tree/d0638e6c9b1f30388df3fd3187951b547c422883) can lack individual byte symbols. After looking up a whole piece, the fallback must follow the actual vocabulary. We checked every Unicode scalar against the pinned tokenizer. Reserve two positions for automatic markers in structured embedding inputs.
- Check the applicable terms before provisioning files. The [SEA-LION v5 9B card and repository](https://huggingface.co/aisingapore/Qwen-SEA-LION-v5-9B/tree/f34956579aca5a4f6633ca662b77b97d5acfa7b1) give different license signals. The manifest leaves the license as `other`. No external tokenizer is bundled with these entries.

## Protect existing routes during refresh

For new raw checkpoints, add the reviewed pins to [artifacts.json](../../data/artifacts.json) and matching entries to [featured_models.json](../../data/featured_models.json). Use the repository ID as the model ID for a standalone checkpoint. For a documented API model with a separate tokenizer repository, set `asset_only` on the pin and cite the repository revision in the featured entry. Provide reference counts for each new digest in [vectors.json](../../tests/fixtures/vectors.json). Run these commands from the checkout.

```sh
python3 scripts/build_catalog.py --add-pinned
python3 scripts/model_inventory.py --update-readmes
python3 scripts/build_site_data.py
```

The scoped command reads no provider snapshot and leaves existing IDs and prices alone. It rejects new case collisions, nonmatching origins, inferred backends and unreviewed media fields. Replaying the original raw additions from baseline `3f2f422` reproduced the then-current catalog and price file byte for byte. The A.X templates and OpenEmbed image profiles were reviewed separately.

For broader changes use the [metadata review workflow](../../verification/README.md#reviewing-model-changes). It produces a read-only discovery list and separates price and limit approvals by model ID. Even a direct upstream listing needs independent tokenizer evidence.

**Historical baseline.** A full [catalog rebuild](../../scripts/build_catalog.py) from the [models.dev API](https://models.dev/api.json) snapshot with SHA-256 `7378fa121c3a6cf2c91870f2404d0119ca5e3581aa6d57fab97c2a5f2f3fbe30` changed 25 existing model records and three prices on the baseline. These differences include lost image and PDF capabilities on dated GPT-4o models, missing audio rules on Gemini aliases and an added vision rule on Qwen3.8-2.4T-A95B. Rebuilding both versions against that same snapshot isolated the 29 new IDs and one new price proposal for Solar Mini 4.5. All prior routes and prices matched between those builds. The scoped addition does not adopt the proposed price.
