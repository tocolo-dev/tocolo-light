# Model coverage priorities

Reviewed December 11, 2026 against the [model inventory](../models.md), [Artificial Analysis releases](https://artificialanalysis.ai/models/releases) and [models.dev](https://models.dev/). This is a dated check of particular models. A local tokenizer can match a published checkpoint while a provider adds prompts, special tokens or preprocessing.

## December release check

The 13 December entries visible on Artificial Analysis at review time fall into three groups. Each model counts once regardless of effort setting, provider or gateway spelling.

| Evidence available in Lexcount | Models |
| --- | --- |
| Exact raw text with the installed checkpoint artifact | Amazon Ergo, Qwen4 35B A3B, Nanbeige4.3-3B, Ling 3.2 Flash, MiniCPM5-15B-A2.5B, Solar Mini 4.5 |
| Estimate only | GPT-6.3 Astra, MiniMax M4, GLM-5.4 |
| No specific entry verified | [Nex N3-Flash-Preview](https://artificialanalysis.ai/models/nex-n3-flash-preview), [Beam 2.0 pre-RL](https://artificialanalysis.ai/models/reflection-beam-2-0-pre-rl-checkpoint), [MAI Code 2.1](https://artificialanalysis.ai/models/mai-code-2-1), [Muse Ember 1.1](https://research.meta.ai/blog/muse-ember-1-1) |

Exact entries refer to `Amazon-FMR/Ergo`, `Qwen/Qwen4-35B-A3B` and the pinned IDs below. Release month on a leaderboard can differ from a catalog date. Keep `muse-ember-1.1` separate from `meta/muse-ember`. Seek a versioned tokenizer or attributable counts for each missing model before selecting a backend.

### Evidence for estimates

- **GPT-6.3 Astra.** [OpenAI's model page](https://developers.openai.com/api/docs/models/gpt-6.3-astra) specifies a 1,050,000-token window and 128,000-token output cap. The [tiktoken registry reviewed](https://github.com/openai/tiktoken/blob/212b893ba940cba53476851103d2e5c1d0020c6e/tiktoken/model.py) has no GPT-6.3 mapping. The measured GPT-6.2 frame is specific to its route. GPT-6.3 stays on the generic text estimate. Look for SDK data or public usage pairs with explicit request bodies, including Korean and decomposed Unicode.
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

The raw limit applies to **one sequence including any caller-supplied task instructions**. It reserves the automatic single-sequence special tokens reported by the pinned tokenizer. Include instructions such as `query: ` and `passage: ` when you count the text. Reserve any extra application template separately. Only OpenEmbed among the profiles below has a verified image rule.

| Pinned checkpoints | Window | Maximum raw tokens | Basis |
| --- | ---: | ---: | --- |
| [BGE base v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5/tree/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a), [E5 base v2](https://huggingface.co/intfloat/e5-base-v2/tree/f52bf8ec8c7124536f0efb74aca902b2995e5bcd), [E5 small v2](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52), [mxbai large v1](https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1/tree/b33106f585b9ce46904ad7443a3b52b7a63e231c) | 512 | 510 | Reserve `[CLS]` and `[SEP]`. |
| [Multilingual E5 base](https://huggingface.co/intfloat/multilingual-e5-base/tree/d128750597153bb5987e10b1c3493a34e5a4502a), [small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3), [large instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct/tree/274baa43b0e13e37fafa6428dbc7938e62e5c439), [Nomic text v2 MoE](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe/tree/1066b6599d099fbb93dfcb64f9c37a7c9e503e85) | 512 | 510 | Reserve `<s>` and `</s>`. |
| [Nomic text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/tree/e9b6763023c676ca8431644204f50c2b100d9aab) | 8,192 | 8,190 | The [sentence encoder](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/blob/e9b6763023c676ca8431644204f50c2b100d9aab/sentence_bert_config.json) uses 8,192. Enable context scaling as described in the card for deployments beyond 2,048. |
| [Jina v3](https://huggingface.co/jinaai/jina-embeddings-v3/tree/ab036b023d30b4d1138c4c3bfa9f0c445ab455d6), [NVIDIA Llama Nemotron Embed 1B v2](https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2/tree/113abe4acafa848e77ead9c0623205e511932348) | 8,192 | 8,190 and 8,191 | Jina adds two boundary tokens. NVIDIA adds BOS. The [NVIDIA prompts](https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2/blob/113abe4acafa848e77ead9c0623205e511932348/config_sentence_transformers.json) count separately. |
| [Jina v4](https://huggingface.co/jinaai/jina-embeddings-v4/tree/853c867b65b749f3c3c72a06868140d842e04f06) | 32,768 | 32,768 | No automatic special tokens in the raw file. Include the processor's actual text wrapper. See the corrected Qwen Research License on the card. |
| OpenEmbed [0.8B](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/tree/e55035dd7ef8364386ed7a1a256cd1db06e720ed), [2B](https://huggingface.co/UCSC-VLAA/OpenEmbed-2B/tree/1bf57506842c25c825e055b9cfea628cdf4db490), [4B](https://huggingface.co/UCSC-VLAA/OpenEmbed-4B/tree/6a63c585670cfe198e4aa69ff0288c1468863189), [9B](https://huggingface.co/UCSC-VLAA/OpenEmbed-9B/tree/ff30290a535c846b939f8c1a63c643b1c5d2e7e2) | 262,144 | 262,143 | The text configuration sets an upper bound. Reserve the appended `<embedding>` token. A smaller serving limit may apply. |

The four OpenEmbed revisions publish identical tokenizer bytes. Each normalizes line endings with a regex replacement followed by NFC. For example, a trailing newline disappears, and a run of newlines between two words becomes one. Raw counting excludes the automatic `<embedding>` suffix. A literal suffix already present in the input counts once. The [model card](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/blob/e55035dd7ef8364386ed7a1a256cd1db06e720ed/README.md) distinguishes the Apache-2.0 tokenizer and processor from the CC BY-NC 4.0 weights.

### Verification and next steps

Each of the 29 new catalog entries matched Hugging Face Tokenizers 0.22.2 on 249 [verification strings](../../scripts/verification/oracles.py) with seed 612455. The 7,221 pairs cover 21 distinct tokenizer files. Disable padding, truncation and automatic special tokens for raw comparisons. The [checkpoint tests](../../tests/counts.rs) also check literal markers, blank lines and input limits. File sharing across repositories reduces download size but cannot establish shared processed input limits.

The OpenEmbed normalizer uses the regex `\n$` before NFC. Python Tokenizers 0.22.2 treats `$` as a line end. The optional Rust reference with fancy-regex treats it as the end of the input. On the [mixed CRLF and blank-line fixture](../../tests/counts.rs), the same unmodified tokenizer file produces 30 and 31 tokens respectively. Lexcount follows the Python result. The [Rust comparison](../../src/backends/hf_bpe.rs) checks both counts explicitly.

### OpenEmbed processor

The [default template](https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B/blob/e55035dd7ef8364386ed7a1a256cd1db06e720ed/chat_template.jinja) adds a user turn and pooling marker. Transformers 5.23.0 also selects NFC alone in place of the raw tokenizer’s regex and NFC. For example, `a\n\nb\n` has three raw tokens and nine processed positions. Adding a fixed five tokens would undercount it. `profile_request` and `compare_request` check the processed total against the full window so the pooling marker counts once. The request remains an estimate for other processor versions or serving configurations.

We checked 21 [raw and processed pairs](../../tests/fixtures/open_embed.json) per checkpoint using Python Tokenizers 0.23.2 and Transformers 5.23.0. The processor used blank RGB images and the sum of the attention mask before padding or truncation. The regular verification suite checks the stored pairs, 108 grid counts and eight expected rejections across the four pinned processors. See [embedding input conventions](../multimodal.md#embedding-processors) for the supported shapes.

To regenerate the reference counts independently, run `python3 scripts/eval/verify_checkpoint_inputs.py` after the [verification setup](../../verification/README.md) populates `target/verification/assets` and `target/verification/references`. Use a separate environment with `transformers==5.23.0`, `tokenizers==0.23.2`, `torch==2.8.0`, `torchvision==0.23.0`, `pillow==13.0.0` and `jinja2==3.1.6`. The offline script validates the shared fixture against the 0.8B processor. It needs neither the Rust library nor model weights.

### Remaining gaps

See [Korean checkpoint prompts](korean-tokenizers.md#checkpoint-prompts) for KURE-v3 and A.X. Keep KURE-v2's [unknown input limit](korean-tokenizers.md#embedding-limits) until query expansion and document truncation have separate fixtures. For [speech candidates](https://artificialanalysis.ai/speech-to-text/non-streaming/) such as MAI-Transcribe, require documented billing units or reproducible processor evidence. Latency, hourly rates and word error rates cannot determine token counts.

## Protect existing routes during refresh

For new raw checkpoints, add the reviewed pins to [artifacts.json](../../data/artifacts.json) and matching entries to [featured_models.json](../../data/featured_models.json). Use the repository ID as the model ID for a standalone checkpoint. For a documented API model with a separate tokenizer repository, set `asset_only` on the pin and cite the repository revision in the featured entry. Provide reference counts for each new digest in [vectors.json](../../tests/fixtures/vectors.json). Run these commands from the checkout.

```sh
python3 scripts/build_catalog.py --add-pinned
python3 scripts/model_inventory.py
python3 scripts/build_site_data.py
```

The scoped command reads no provider snapshot and leaves existing IDs and prices alone. It rejects new case collisions, nonmatching origins, inferred backends and unreviewed media fields. Replaying the original raw additions from baseline `3f2f422` reproduced the then-current catalog and price file byte for byte. The A.X templates and OpenEmbed image profiles were reviewed separately.

For broader changes use the [metadata review workflow](../../verification/README.md#reviewing-model-changes). It produces a read-only discovery list and separates price and limit approvals by model ID. Even a direct upstream listing needs independent tokenizer evidence.

**Historical baseline.** A full [catalog rebuild](../../scripts/build_catalog.py) from the [models.dev API](https://models.dev/api.json) snapshot with SHA-256 `7378fa121c3a6cf2c91870f2404d0119ca5e3581aa6d57fab97c2a5f2f3fbe30` changed 25 existing model records and three prices on the baseline. These differences include lost image and PDF capabilities on dated GPT-4o models, missing audio rules on Gemini aliases and an added vision rule on Qwen3.8-2.4T-A95B. Rebuilding both versions against that same snapshot isolated the 29 new IDs and one new price proposal for Solar Mini 4.5. All prior routes and prices matched between those builds. The scoped addition does not adopt the proposed price.
