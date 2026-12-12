# Count a default single-user prompt

[Six additional provider-specific profiles and their measured accuracy](route-framing.md) cover Qwen4-Max, Kimi K3.1 Pro, Muse Wonder, Muse Ember, Step 5 and Amazon Ergo.

GLM-5.4 also supports a single user input on the Z.ai Coding Plan Responses endpoint. Its measured default adds twelve tokens to the installed GLM tokenizer’s raw count. [Route-specific comparisons](route-framing.md#responses-endpoints)

Use `Counter::user_message` in Rust, `Counter.user_message` in Python or `Counter.userMessage` in Node to count a complete text-only input for one user string using the model’s default checkpoint template or its measured request framing. For checkpoint templates, the count includes the generation prompt and any default system or policy text. User-supplied system messages, tools, prior turns and attachments require different serialization. [All supported identifiers](../models.md#single-user-prompts)

```sh
python3 scripts/fetch_tokenizer.py qwen3.8-max --cache ./tokenizers
tocolo --cache ./tokenizers user-message qwen3.8-max 'What are the three laws of thermodynamics?'
```

Eighteen Claude identifiers support this operation with the bundled reconstruction. The method handles the framing and whitespace rules for each model. [Message counts and measured coverage](claude-messages.md)

For Gemini 4 Argon, Carbon and Hydrogen, this operation estimates the full size of one user message on the measured Google Vertex route. It includes the observed whitespace handling and 31-token frame. An empty string is rejected. The raw-text operation preserves whitespace and excludes that frame. [Gemini measurements and examples](gemini4-and-qwen.md#reconstructed-gemini-4-vocabulary)

GPT-6 Astra, Sol and Luna, GPT-6.1 Sol and Terra, and GPT-6.2 Sol and Astra use the bundled encoding plus six tokens for a plain Responses request. MiniMax M4 uses its pinned family tokenizer plus 198 tokens for a plain chat request. Three Amazon Ergo checkpoints and their three Bedrock identifiers use the default Amazon template. [Measurements and observed gateway differences](reading-validation.md)

A prepared counter works offline. Models with external tokenizers use the same file for text and user messages. The result identifies the measured protocol or the pinned template digest and tokenizer method. Published Qwen and Ergo checkpoint IDs return exact quality for their pinned templates. Hosted routes return estimates, including routes reached through a checkpoint family mapping.

## Checkpoint-specific verification

The default single-user templates for K-EXAONE 2.0, Kanana 2 Instruct and O, Nanbeige 4.3, MiniCPM5, Granite 4.2, Molmo3, Shieldstral 1.0, Nemotron 3.5 Bolt and Step 5 Preview cover one user **string**. The [regression cases](../../tests/user_message.rs) use the exact checkpoint IDs. Tools, history and multipart turns remain estimates. [Kanana 2 O](../multimodal.md#kanana-2-o) accounts for its image and audio markers in a single multipart turn. A one-item list is also an estimate on Granite and MiniCPM5 because their templates process lists differently from strings. The adapter reports `chat_template_content_shape_unverified` in those cases.

These totals apply to the published default rendering with the generation prompt. For example, the default Nemotron Bolt prompt for `Hello` takes 10 tokens. Setting `conversational_mode=true` takes 37. If a host applies custom template settings, compare against its rendered prompt or observed usage before relying on these totals.

To compare a particular template, provision its tokenizer and run the verifier with a native library built with `--features ffi`. Repeat `--checkpoint` for more templates. This mode runs 131 common and edge inputs per checkpoint plus the tokenizer’s added-token literals. It skips hosted diagnostics. The December replay used Transformers 5.23.0, Jinja2 3.1.6 and tokenizers 0.23.3.

```sh
python3 scripts/fetch_tokenizer.py ibm-granite/granite-4.2-3b --cache ./tokenizers
python3 scripts/eval/verify_user_messages.py --checkpoint ibm-granite/granite-4.2-3b \
  --cache ./tokenizers --sources ./sources --fetch --output ./granite-check.json
```

## Independent absolute request counts

Cloudflare publishes two identical, text-only user inputs across each of three Qwen routes. The table shows reported input usage and the corresponding local result. Each pair is ordered by the thermodynamics question followed by the recursion question. [Qwen 3.7 Max examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.7-max/) · [Qwen 3.7 Plus examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.7-plus/) · [Qwen 3.8 Max examples](https://developers.cloudflare.com/ai/models/alibaba/qwen3.8-max/)

| Route | Local raw text | Local complete prompt | Reported input tokens |
| --- | ---: | ---: | ---: |
| Qwen 3.7 Max | 9, 11 | 19, 21 | 19, 21 |
| Qwen 3.7 Plus | 9, 11 | 19, 21 | 19, 21 |
| Qwen 3.8 Max | 9, 11 | 61, 63 | 57, 59 |

For Qwen 3.8 Max, both recorded totals were four below the default public checkpoint rendering. Both the checkpoint and hosted route registered a two-token increase between questions. This illustrates the difference between matching a change in usage and predicting the entire request. The implementation retains the published default configuration. [Per-request evidence](../evidence/user-message-results.json) · [Ten-route marginal comparison](prompt-templates.md)

## Implementation and verification

Qwen’s default template strips surrounding whitespace, places the user’s text between role markers, then opens the assistant turn. The NVIDIA classifier inserts the stripped content into its policy prompt, following a literal space. For repeated counts, Rust encodes the region containing the payload and its adjacent delimiters. The fixed count outside that region comes from the pinned template and tokenizer. No Jinja renderer is needed at runtime. Literal role markers present in the user's text follow the checkpoint tokenizer’s own matching rules. Qwen rejects a standalone tool response according to the upstream template. [Rust implementation](../../src/request/templates.rs) · [Template and tokenizer pins](../../data/artifacts.json)

The original 13 Qwen and NVIDIA IDs were compared with the complete Jinja-rendered prompt encoded by the Hugging Face tokenizer on 137 shared inputs plus 44 template edge cases apiece. The checks include empty input, embedded NUL, every Python whitespace character, combining marks and rejection behavior. Across five pinned checkpoints we also checked all 6,533 added-token literals individually. [Per-suite counts, reference vectors and sources](../evidence/user-message-results.json)

Build the native release library and set `TOCOLO_LIBRARY` to its absolute path. For the independent replay install Transformers 5.26.0, tokenizers, Jinja2 and their dependencies, and provision the six distinct tokenizer files. The three Ergo checkpoints share one tokenizer digest. The first run can fetch the pinned upstream templates, public diagnostic prompts and gateway examples. Omit `--fetch` for a subsequent offline replay.

```sh
for model in Amazon-FMR/Ergo Qwen/Qwen3.5-35B-A3B qwen3.6-35b-a3b qwen3.8-max qwen3.8-flash nvidia/nemotron-3.5-content-safety; do
  python3 scripts/fetch_tokenizer.py "$model" --cache ./tokenizers
done
python3 scripts/eval/verify_user_messages.py --cache ./tokenizers --sources ./sources --fetch --output ./user-message-results.json
```

## DeepSeek V4.1 Flash and GLM‑5.3 Flash

Use `deepseek-ai/DeepSeek-V4.1-Flash-1017` or `zai-org/GLM-5.3-Flash` for the exact count of a single user string rendered with the checkpoint’s default chat template and generation prompt. The DeepSeek template uses its default high thinking effort, while GLM defaults to Max. Both preserve whitespace in the user string. DeepSeek rejects a literal `<｜deepseek_image｜>` in a text message. Its raw text operation still counts that literal. [DeepSeek template](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/chat_template.jinja) · [GLM template](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/chat_template.jinja)

Each checkpoint and its two hosted aliases matched the full Jinja rendering on 181 inputs, comprising 137 shared prompts and 44 template edge cases. We also checked every tokenizer-defined special or added token as user content, including the expected DeepSeek validation error. The hosted IDs `deepseek-flash`, `deepseek-v4-flash`, `glm-5.3-flash` and `glm-5.3-flashx` report estimates because the service controls its own framing. [Counts and tokenizer revisions](../evidence/user-message-results.json) · [Public hosted recordings](route-framing.md#deepseek-glm-and-gpt)
