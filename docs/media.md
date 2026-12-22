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
  overhead (`ToolOverhead { base, per_tool }`, e.g. `16 + 8/tool` for OpenAI/
  universal, `24 + 12/tool` for Claude, `12 + 6/tool` for Gemini) to each
  tool's `name`, `description`, and serialized JSON parameter schema.
- `fit_messages(messages, max_tokens, keep_leading)` returns a zero-alloc
  `FitPlan { kept_leading, drop_start, drop_end, dropped_count, kept_count,
  total_tokens }` in a single O(N) pass, evicting the oldest non-leading turns
  until the conversation fits within `max_tokens`.

## Metadata-Only Multimodal Accounting (`tocolo_light::media`)

`tocolo_light::media` (and `MediaEstimator` / `tocolo_light_media_*` across the
C ABI and all 9 bindings) computes model-specific image, audio, and video token
counts purely from metadata (`width`, `height`, `detail`, `frames`, `rate`,
`millis`, `soundtrack`) in **~5–10 nanoseconds** with zero heap allocations and
zero file decoding.

### Supported Models (Strict Resolution)

Because one text tokenizer family can span multiple distinct vision/audio token
policies, `media::Profile::new` **never resolves text family names** like
`"o200k"` or `"universal"` — it requires a specific model ID (case-insensitive,
with or without provider prefix):

| Media Profile | Model IDs | Image | Audio | Video |
| --- | --- | :---: | :---: | :---: |
| `gpt-5.4` | `gpt-5.4`, `openai/gpt-5.4` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `gpt-5.5` | `gpt-5.5`, `openai/gpt-5.5` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `gpt-6` | `gpt-6-astra`, `openai/gpt-6-astra` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `claude` | `claude-sonnet-4-6`, `anthropic/claude-sonnet-4-6` | Yes (`auto`) | — | — |
| `claude-high` | `claude-opus-4-7`, `claude-sonnet-5-5` | Yes (`auto`) | — | — |
| `gemini-2.5` | `gemini-2.5-flash`, `gemini-2.5-pro` | Yes (`auto`, `low`, `high`) | Yes (32 tok/s) | — |
| `gemini` | `gemini-3-flash-preview`, `gemini-3-pro-preview`, `gemini-3.5-flash`, `gemini-4-argon`, `gemini-4-hydrogen` | Yes (`auto`, `low`, `medium`, `high`, `original`) | Yes (25 tok/s) | Yes (1 fps + optional soundtrack) |
| `gemma-4` | `google/gemma-4-31B-it` | Yes (`auto`, `low`, `high`, `original`) | — | — |
| `gemma-conformer` | `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it` | Yes | Yes (16 kHz, clips >30 s) | — |
| `gemma-unified` | `google/gemma-4-12B-it` | Yes | Yes (16 kHz, ≤30 s) | — |
| `llama-4` | `meta-llama/Llama-4-Scout-17B-16E-Instruct`, `Llama-4-Maverick-17B-128E-Instruct` | Yes (`auto`) | — | — |
| `qwen` | `Qwen/Qwen3.5-9B`, `Qwen/Qwen4-35B-A3B` | Yes (`auto`) | — | — |

Formulas were validated against 118,135 Tocolo reference combinations plus
recorded Gemma 4, Llama 4, and Gemini 3 media fixtures (see historical report
at [research/media-lab.md](research/media-lab.md)).
