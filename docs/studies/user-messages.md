# Count a default single-user prompt

Use `Counter::user_message` in Rust, `Counter.user_message` in Python or `Counter.userMessage` in Node for one user string. The result includes the checkpoint’s default generation prompt and any default system or policy text, or the estimated framing for a measured service. Use the request helpers for a custom system message, tools, history or attachments. [Supported identifiers](../models.md#single-user-prompts)

```sh
python3 scripts/fetch_tokenizer.py qwen3.8-max --cache ./tokenizers
tocolo --cache ./tokenizers user-message qwen3.8-max 'What are the three laws of thermodynamics?'
```

## Checkpoint and hosted IDs

A prepared counter works offline. The same tokenizer file serves raw text and user messages. For `Hello`, each raw count below is one token. The totals are exact for the named checkpoints and default settings.

| Checkpoint | Complete prompt | Scope |
|---|---:|---|
| [`tencent/Hy4`](https://huggingface.co/tencent/Hy4/blob/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d/chat_template.jinja) and [`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/chat_template.jinja) | 22 | High reasoning. Both preserve surrounding whitespace. |
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README-tokenizer.md) | 23 | High reasoning. Sixteen prefix tokens and six suffix tokens surround the user’s ordinary text. |
| [`CohereLabs/command-a-plus-05-2026-bf16`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16/blob/5fb6fde5fd12ff89356aae552e11883bc49f069b/chat_template.jinja) | 115 | Includes the default system instructions. |
| [`CohereLabs/North-Mini-Code-1.0`](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/d11e61a842617a22dc328552fa5bb86231ee4f37/chat_template.jinja) | 117 | The two Cohere checkpoints share tokenizer bytes and use different templates. |

Qwen4 encodes user content separately from control tokens. The publisher’s example with a literal `<think>` takes 36 tokens. Flattening the compatibility template changes the count. The [Qwen4 regression test](../../tests/user_message.rs) checks the ranked encoding directly.

The hosted IDs `qwen4-35b-a3b`, `command-a-plus-05-2026`, `north-mini-code-1-0` and `north-mini-code-1.0` support raw text. They reject `user_message` because their framing is unverified. The distinct `qwen4-max` route returns a measured estimate. [Other measured routes](route-framing.md) include Kimi K3.1 Pro, Muse Wonder, Muse Ember, Step 5 and Amazon Ergo.

GLM-5.4 uses the measured Z.ai Coding Plan Responses default of twelve tokens plus the installed GLM tokenizer’s raw count. [Route comparisons](route-framing.md#responses-endpoints)

Eighteen Claude identifiers support this operation with the bundled reconstruction. The method handles the framing and whitespace rules for each model. [Message counts and measured coverage](claude-messages.md)

For Gemini 4 Argon, Carbon and Hydrogen, this operation estimates the full size of one user message on the measured Google Vertex route. It includes the observed whitespace handling and 31-token frame. An empty string is rejected. The raw-text operation preserves whitespace and excludes that frame. [Gemini measurements and examples](gemini4-and-qwen.md#reconstructed-gemini-4-vocabulary)

GPT-6 Astra, Sol and Luna, GPT-6.1 Sol and Terra, and GPT-6.2 Sol and Astra use the bundled encoding plus six tokens for a plain Responses request. [GPT-6.3 Astra](model-gaps.md#evidence-for-estimates) uses the same adjustment based on OpenRouter Responses at low reasoning effort. MiniMax M4 uses its pinned family tokenizer plus 198 tokens for a plain chat request. Three Amazon Ergo checkpoints and their three Bedrock identifiers use the default Amazon template. Hosted routes return estimates. [Measurements and observed gateway differences](reading-validation.md)

## Checkpoint-specific verification

The default single-user templates for K-EXAONE 2.0, Kanana 2 Instruct and O, Nanbeige 4.3, MiniCPM5, Granite 4.2, Molmo3, Shieldstral 1.0, Nemotron 3.5 Bolt and Step 5 Preview cover one user **string**. The [regression cases](../../tests/user_message.rs) use the exact checkpoint IDs. Tools, history and multipart turns remain estimates. [Kanana 2 O](../multimodal.md#kanana-2-o) accounts for its image and audio markers in a single multipart turn. A one-item list is also an estimate on Granite and MiniCPM5 because their templates process lists differently from strings. The adapter reports `chat_template_content_shape_unverified` in those cases.

Settings matter even within a family. For `Hello`, Nemotron 3.5 Bolt E2B and E4B BF16 each use 10 tokens by default and 37 with `conversational_mode=true`. The 74B BF16 checkpoint uses 17 by default.

Build with `cargo build --release --locked --features ffi --lib` and set `TOCOLO_LIBRARY` to the absolute path of the shared library. The examples below use Transformers 5.23.0, Jinja2 3.1.6 and Tokenizers 0.23.3. Repeat `--checkpoint` to select more Jinja templates. The focused run checks common prompts, Unicode and template edges, Korean text, scalar regression cases and added-token literals. It skips hosted diagnostics.

```sh
python3 scripts/fetch_tokenizer.py ibm-granite/granite-4.2-3b --cache ./tokenizers
python3 scripts/eval/verify_user_messages.py --checkpoint ibm-granite/granite-4.2-3b \
  --cache ./tokenizers --sources ./sources --fetch --output ./granite-check.json
```

## Text history estimates

For example, the [library-hours conversation](../../tests/fixtures/history_chat.json) needs **538 tokens** on `K-intelligence/Midm-2.0-Base-Instruct`. The message bodies use 22. The default prompt and generation markers add 500 and the three turn headers add 16. Counting only the bodies or charging the same overhead on every checkpoint misses most of the budget.

With a pinned tokenizer, `count_request` and `chat_detailed` can use [measured framing](../../data/chat_frames.json) for text histories on 126 checkpoint IDs. The IDs share 91 template digests and 69 tokenizer files. These counts return **Estimate** and `checkpoint_chat_framing_estimated`. Keep the exact single-user operation for one plain user string. Hosted aliases can wrap the same vocabulary in different instructions.

- A supplied system instruction may replace a long default. The default templates on Phi-3 Medium, Phi-4 Reasoning and Llama3 ChatQA 1.5 can discard that instruction. Check for `checkpoint_system_ignored`. The analogous warnings for developer text and prior assistant reasoning are `checkpoint_developer_ignored` and `checkpoint_prior_reasoning_ignored`.
- Tocolo joins adjacent text parts in this estimate and reports `chat_template_content_shape_unverified` on multi-part bodies. A renderer can stringify the list, insert separators or reject it. Use scalar strings where possible.
- Named messages, tools, media, schema options and unmeasured role combinations take their existing adapter or fallback path. The estimate does not validate a conversation against the checkpoint’s input rules.

[The calibration script](../../scripts/eval/measure_chat_frames.py) measures a default generation prompt with five short probes, then checks the resulting role charges on longer conversations. A newline after punctuation or a leading space can change the encoding. The [runtime](../../src/request/templates/dialogue.rs) counts those boundaries with the message where needed. Optional fields qualify only when changing their content and position gives consistent results. The [tests](../../tests/user_message/dialogue.rs) compare 642 counts against separately rendered inputs, including 163 on 31 checkpoints from the [Korean study](korean-tokenizers.md). These are regression cases shared across IDs.

Use the same pinned sources and environment as above. With the full tokenizer cache, run both checks offline.

```sh
python3 scripts/eval/measure_chat_frames.py --cache ./tokenizers --sources ./sources
TOCOLO_TEST_CACHE=./tokenizers cargo test --release --locked --test user_message -- --include-ignored dialogue::
```

When a pin changes, stage new measurements with `--output-dir ./target/chat-review`. Inspect the diff in both generated files before updating the table and fixtures.

## Independent absolute request counts

Cloudflare publishes two identical, text-only user inputs across each of three Qwen routes. The table shows reported input usage and the corresponding local result. Each pair is ordered by the thermodynamics question followed by the recursion question. [Qwen 3.7 Max examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.7-max/) · [Qwen 3.7 Plus examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.7-plus/) · [Qwen 3.8 Max examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.8-max/)

| Route | Local raw text | Local complete prompt | Reported input tokens |
| --- | ---: | ---: | ---: |
| Qwen 3.7 Max | 9, 11 | 19, 21 | 19, 21 |
| Qwen 3.7 Plus | 9, 11 | 19, 21 | 19, 21 |
| Qwen 3.8 Max | 9, 11 | 61, 63 | 57, 59 |

For Qwen 3.8 Max, both recorded totals were four below the default public checkpoint rendering. Both the checkpoint and hosted route registered a two-token increase between questions. This illustrates the difference between matching a change in usage and predicting the entire request. The implementation retains the published default configuration. [Per-request evidence](../evidence/user-message-results.json) · [Ten-route marginal comparison](prompt-templates.md)

## Implementation and verification

The Qwen3.5, Qwen3.6 and Qwen3.8 templates below trim surrounding whitespace and reject standalone tool responses. Qwen4 preserves whitespace. Nemotron 3.5 Content Safety inserts the trimmed content into its policy prompt after a literal space. For repeated counts, Rust encodes the region containing the payload and its adjacent delimiters. The fixed count outside that region comes from the pinned template and tokenizer. No Jinja renderer is needed at runtime. Literal role markers present in the user's text follow the checkpoint tokenizer’s own matching rules. [Rust implementation](../../src/request/templates.rs) · [Template and tokenizer pins](../../data/artifacts.json)

The [original results](../evidence/user-message-results.json) include 13 Qwen and NVIDIA IDs checked on 137 shared inputs and 44 template edge cases. The focused replay below checks the current IDs for those five templates, including two additional direct Qwen checkpoints. It uses three distinct tokenizer files. The Qwen3.5 and Qwen3.6 templates share a tokenizer, as do the two Qwen3.8 templates.

```sh
for model in Qwen/Qwen3.5-35B-A3B Qwen/Qwen3.8-2.4T-A95B nvidia/nemotron-3.5-content-safety; do
  python3 scripts/fetch_tokenizer.py "$model" --cache ./tokenizers
done
python3 scripts/eval/verify_user_messages.py \
  --checkpoint Qwen/Qwen3.5-35B-A3B \
  --checkpoint Qwen/Qwen3.6-35B-A3B \
  --checkpoint Qwen/Qwen3.8-2.4T-A95B \
  --checkpoint Qwen/Qwen3.8-Flash-Next \
  --checkpoint nvidia/Nemotron-3.5-Content-Safety \
  --cache ./tokenizers --sources ./sources --fetch --output ./qwen-nvidia-check.json
```

For the full Jinja replay, omit all `--checkpoint` filters and prepopulate `--cache` with the tokenizers for every eligible template. The full run also reads archived diagnostic prompts and gateway examples. In both modes, `--fetch` retrieves missing public references, including pinned templates and configurations. Provision tokenizer files separately. Omit `--fetch` to replay offline. Neither mode calls a hosted model.

## DeepSeek V4.1 Flash and GLM‑5.3 Flash

Use `deepseek-ai/DeepSeek-V4.1-Flash-1017` or `zai-org/GLM-5.3-Flash` for the exact count of a single user string rendered with the checkpoint’s default chat template and generation prompt. The DeepSeek template uses its default high thinking effort, while GLM defaults to Max. Both preserve whitespace in the user string. DeepSeek rejects a literal `<｜deepseek_image｜>` in a text message. Its raw text operation still counts that literal. [DeepSeek template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/chat_template.jinja) · [GLM template](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja)

Each checkpoint and its two hosted aliases matched the full Jinja rendering on 181 inputs, comprising 137 shared prompts and 44 template edge cases. We also checked every tokenizer-defined special or added token as user content, including the expected DeepSeek validation error. The hosted IDs `deepseek-flash`, `deepseek-v4-flash`, `glm-5.3-flash` and `glm-5.3-flashx` report estimates because the service controls its own framing. [Counts and tokenizer revisions](../evidence/user-message-results.json) · [Public hosted recordings](route-framing.md#deepseek-glm-and-gpt)
