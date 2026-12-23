# Chat Message Lists & Multimodal Media Accounting

Tocolo Light provides two zero-allocation, `#![no_std]` helpers alongside its
raw-text estimator so developers can budget realistic chat requests and
multimodal attachments without pulling in tokenizers or media decoders.

## Chat Message Lists (`chat_tokens` / `chat_estimate`)

Raw text estimation deliberately excludes request framing. When you have a list
of `{role, content, name?}` messages, `Estimator::chat_tokens` and
`Estimator::chat_estimate` sum each field's estimated tokens plus documented
per-family chat-template overhead:

| Profile Group | `per_message` | `per_name` | `reply_primer` | Typical Template |
| --- | ---: | ---: | ---: | --- |
| `o200k`, `cl100k`, `qwen*`, `deepseek`, `kimi`, `glm*`, `grok*`, `minimax`, `command-a*`, `universal` | 3 | 1 | 3 | ChatML / OpenAI (`<\|im_start\|>role\n...<\|im_end\|>\n`) |
| `claude-legacy`, `claude-modern`, `llama3`, `llama4` | 4 | 1 | 3 | Header/turn delimiters (`<\|start_header_id\|>...<\|eot_id\|>`) |
| `gemma2`, `gemma3`, `gemma4`, `gemini4` | 3 | 1 | 2 | `<start_of_turn>role\n...<end_of_turn>\n` |
| `mistral*` | 2 | 1 | 2 | `[INST] ... [/INST]` |

- Empty message lists always return `0` tokens (no reply primer added).
- Omit the optional `name` field when no name is present. Go and C++ use
  an empty string to mean absent. Interfaces that can express an explicitly
  present empty name, including the JSON CLI and Python, add the per-name
  framing charge for it.
- Framing totals exclude hidden provider system prompts and multimodal
  attachments; count tool schemas with `tools_tokens` or combine messages,
  tools, and media parts via `request_tokens` (or CLI `--chat`, which scores
  OpenAI/Anthropic `"tools"` arrays automatically).
- Available natively in Rust (`Estimator::chat_tokens`, `chat_estimate`,
  `chat_overhead`, `tools_tokens`, `fit_messages`, `request_tokens`), C ABI
  (`tocolo_light_v3_chat_overhead`, `tocolo_light_v3_tool_overhead`), and all
  language bindings.

## Tool Schemas & Sliding-Window Context Fitting

- `tools_tokens` (`method = "tocolo-light-tools-v1"`) adds per-family schema
  overhead (`ToolOverhead { base, per_tool }`: `12 + 8/tool` for OpenAI/Qwen/
  DeepSeek/Kimi/GLM/Grok/MiniMax/Command A/universal, `16 + 10/tool` for
  Claude/Llama, `10 + 7/tool` for Gemini/Gemma, and `8 + 6/tool` for Mistral)
  to each tool's `name`, `description`, and serialized JSON parameter schema.
- `fit_messages(messages, max_tokens, keep_leading)` returns a zero-alloc
  `FitPlan { kept_leading, drop_start, drop_end, dropped_count, kept_count,
  total_tokens }` in a single O(N) pass in Rust. Leading messages get
  priority. The plan may keep fewer than requested or drop the entire
  suffix, including the newest question. Check both boundaries before
  applying it. Subtract tool, media and output reserves first. See the
  [tested history example](integrations.md).

### Counting multipart messages and schemas

In `--chat` and JSONL `messages`, the CLI counts each text block separately,
then adds the role, optional name and framing once per message. Python,
JavaScript and Ruby follow the same rule. Supported text blocks have no
type, a null type, or type `text`, `input_text` or `output_text`. A text value
must be a string or null. Count image and audio metadata separately.
A JSONL row containing only a `content` array is raw text. Its text blocks
are concatenated without chat framing.

For tools, a nested `function` object supplies the tool fields when present.
A non-null `parameters` takes priority over `input_schema`. The CLI compacts
schema objects, preserving key order and number spelling. Whitespace inside
strings remains significant. For identical estimates with unusual numbers,
key order or duplicate keys, pass the same serialized schema **string** to
every adapter. Check the actual outgoing request and its framing separately
for strict enforcement.

## Metadata-Only Multimodal Accounting (`tocolo_light::media`)

`tocolo_light::media` (and `MediaEstimator` / `tocolo_light_media_*` across the
C ABI and the language bindings) estimates image, audio and video token
counts from metadata (`width`, `height`, `detail`, `frames`, `rate`,
`millis`, `soundtrack`). The Rust core uses no heap allocation or file
decoding. The historical **~5–10 ns** measurement covers the core call.
Language adapters add conversion and call costs.

### Supported Models (Strict Resolution)

Because one text tokenizer family can span multiple distinct vision/audio token
policies, `media::Profile::new` **never resolves text family names** like
`"o200k"` or `"universal"` — it requires a specific model ID (case-insensitive,
with a provider prefix required for three ambiguous Qwen names):

| Media Profile | Representative Model IDs (100+ verified upstream IDs supported) | Image | Audio | Video |
| --- | --- | :---: | :---: | :---: |
| `gpt-4o` | `gpt-4o`, `gpt-4o-2024-08-06`, `gpt-4o-2024-11-20`, `gpt-4.1` (`openai/`) | Yes (`auto`, `low`, `high`) | — | — |
| `gpt-5` | `gpt-5`, `gpt-5-pro`, `gpt-5.1` (`openai/`) | Yes (`auto`, `low`, `high`) | — | — |
| `o3` | `o1`, `o3`, `o3-pro` (`openai/`) | Yes (`auto`, `low`, `high`) | — | — |
| `gpt-5.2` | `gpt-5.2`, `gpt-5.2-pro` (`openai/`) | Yes (`auto`, `low`, `high`) | — | — |
| `gpt-5.4` | `gpt-5.3-codex`, `gpt-5.4`, `gpt-5.4-mini`, `gpt-5.4-nano`, `gpt-5.4-pro` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `gpt-5.5` | `gpt-5.5`, `gpt-5.5-pro` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `gpt-5.6` | `gpt-5.6`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `gpt-6` | `gpt-6-astra`, `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-*`, `gpt-6.2-*`, `gpt-6.3-astra` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `claude` | `claude-haiku-4-5`, `claude-sonnet-4-5`, `claude-sonnet-4-6`, `claude-opus-4-1/4-5/4-6` (+ dated snapshots) | Yes (`auto`) | — | — |
| `claude-high` | `claude-opus-4-7/4-8/5/5-5`, `claude-sonnet-5/5-5`, `claude-haiku-5-5`, `claude-fable-5*` | Yes (`auto`) | — | — |
| `gemini-2.5` | `gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.5-pro`, `gemini-*-latest` | Yes (`auto`, `low`, `high`) | Yes (32 tok/s) | — |
| `gemini` | `gemini-3-*`, `gemini-3.1-*`, `gemini-3.5-*`..`3.8-*`, `gemini-4-argon/carbon/hydrogen/neon` | Yes (`auto`, `low`, `medium`, `high`, `original`) | Yes (25 tok/s) | Yes (1 fps + optional soundtrack) |
| `gemma-4` | `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it`, `google/embeddinggemma-2` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `gemma-conformer` | `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `aisingapore/Gemma-SEA-LION-v5-E2B` | Yes | Yes (16 kHz, clips >30 s) | — |
| `gemma-unified` | `google/gemma-4-12B-it` | Yes | Yes (16 kHz, ≤30 s) | — |
| `llama-4` | `meta-llama/Llama-4-Scout-17B-16E-Instruct`, `Llama-4-Maverick-17B-128E-Instruct`, Bedrock `meta.llama4-*` | Yes (`auto`) | — | — |
| `qwen` | `Qwen/Qwen3.5-*`, `Qwen/Qwen3.8-*`, `Qwen/Qwen4-35B-A3B`, `qwen3-vl-*`, `nvidia/Cosmos-Reason2-32B`, `aisingapore/Qwen-SEA-LION-v5-*` | Yes (`auto`) | — | — |

These profiles follow the pinned catalog in NOTICE. Moving aliases can drift.
For example, `gemini-pro-latest` maps to the Gemini 2.5 media rules here.
A later Tocolo reference (`727ecc0`) uses 25 audio tokens per second for
that name, while this snapshot uses 32. Prefer a specific model version.

Formulas were validated against 118,135 Tocolo reference combinations plus
recorded Gemma 4, Llama 4, and Gemini 3 media fixtures (see historical report
at [research/media-lab.md](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/media-lab.md)).
