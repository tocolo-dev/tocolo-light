# Model Routing

Tocolo Light ships **26 calibrated model families** plus the model-agnostic
**`universal`** frontier median (`Profile::Universal`). The exact lookup table
covers 524 IDs in Tocolo's pinned model catalog
(`aeb5862095ad4af98f802563f786329bfdb76568`) via 733 exact spellings (family
names, 1-word provider shorthands, and provider prefixes).

## Resolution Modes

1. **Zero-argument `universal` default**: calling `tokens(text)` or
   `estimate(text)` (or passing `"universal"` / `"auto"`) scores against the
   build-time median of 10 frontier families — **7.56%** Exact-19 / **8.89%**
   All-26 WAPE on held-out `policy19/everyday` (versus 34.20% for `chars / 4`).
2. **Strict resolution (`Estimator::new`)**: case-insensitive exact match on
   any full model ID, family name, `"universal"`/`"auto"`, or 1-word shorthand
   (`"gpt"`, `"openai"`, `"claude"`, `"anthropic"`, `"gemini"`, `"google"`,
   `"gemma"`, `"llama"`, `"meta"`, `"qwen"`, `"deepseek"`, `"mistral"`,
   `"grok"`, `"xai"`, `"glm"`, `"kimi"`, `"moonshot"`, `"minimax"`,
   `"cohere"`, `"command"`). Rejects unknown strings.
3. **Flexible resolution (`Estimator::for_model` / CLI `--loose`)**: tries
   strict match first, then strips provider prefixes and matches family prefixes
   for unreleased snapshots (e.g., `"gpt-6-mini-2027"` -> `o200k`,
   `"claude-sonnet-6"` -> `claude-modern`), falling back cleanly to `universal`
   for completely unknown names. Check the resolved family before routing.

Every text result is an estimate of **raw text** (use `chat_tokens` for chat
framing and `media::Profile` / `MediaEstimator` for multimodal attachments; see
[media.md](media.md)). The reference column below describes the counter used
during calibration for one representative per family. Even an exact local
representative can differ from another member or a hosted service. The Claude,
Gemini, and Grok profiles follow Tocolo's reconstructions or proxies.

| Family | Calibration representative | Local reference |
| --- | --- | --- |
| `universal` | 10-frontier median (`auto` / no-arg default) | derived |
| `o200k` | `gpt-4o` | exact |
| `cl100k` | `gpt-4` | exact |
| `claude-legacy` | `claude-sonnet-4-6` | estimate |
| `claude-modern` | `claude-sonnet-5-5` | estimate |
| `gemma3` | `gemini-2.5-flash` | estimate |
| `gemma4` | `google/gemma-4-31B-it` | exact |
| `gemini4` | `gemini-4-hydrogen` | estimate |
| `llama3` | `meta-llama/Llama-3.1-8B-Instruct` | exact |
| `llama4` | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | exact |
| `qwen3` | `Qwen/Qwen3-8B` | exact |
| `qwen3.5` | `Qwen/Qwen3.5-9B` | exact |
| `qwen4` | `Qwen/Qwen4-35B-A3B` | exact |
| `deepseek` | `deepseek-ai/DeepSeek-V3` | exact |
| `mistral-legacy` | `mistralai/Mistral-7B-Instruct-v0.3` | exact |
| `mistral` | `mistralai/Mistral-Small-4-119B-2603` | exact |
| `kimi` | `moonshotai/Kimi-K2.6` | exact |
| `glm5` | `zai-org/GLM-5` | exact |
| `grok` | `grok-4.7` | estimate |
| `minimax` | `MiniMaxAI/MiniMax-M2` | exact |
| `command-a` | `command-a-03-2025` | exact |
| `command-a-plus` | `command-a-plus-05-2026` | exact |
| `mistral-large` | `mistralai/Mistral-Large-4-1T-A52B` | exact |
| `glm4` | `zai-org/GLM-4.5` | exact |
| `grok-early` | `grok-4.3` | estimate |
| `gemma2` | `gemini-embedding-001` | estimate |
| `mistral-small-3.1` | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | exact |

## Accepted names

The generator matches catalog backend or artifact digest, then adds reviewed
neighboring checkpoints, verified family-series extensions, and explicit
shortcuts. Its optional verification step compares the listed neighbors against
the family representative using development texts. No assertion of equivalence
is made for special tokens, framing or media.

### o200k

`amazon.nova-lite-v1:0` · `amazon.nova-micro-v1:0` · `amazon.nova-pro-v1:0` · `gpt` · `gpt-4.1` · `gpt-4.1-mini` · `gpt-4o` · `gpt-4o-2024-08-06` · `gpt-4o-2024-11-20` · `gpt-4o-mini` · `gpt-4o-mini-tts` · `gpt-5` · `gpt-5-mini` · `gpt-5-nano` · `gpt-5-pro` · `gpt-5.1` · `gpt-5.1-codex` · `gpt-5.1-codex-max` · `gpt-5.2` · `gpt-5.2-codex` · `gpt-5.2-pro` · `gpt-5.3-codex` · `gpt-5.4` · `gpt-5.4-mini` · `gpt-5.4-nano` · `gpt-5.4-pro` · `gpt-5.5` · `gpt-5.5-pro` · `gpt-5.6` · `gpt-5.6-luna` · `gpt-5.6-sol` · `gpt-5.6-terra` · `gpt-6-astra` · `gpt-6-astra-healthcare` · `gpt-6-luna` · `gpt-6-luna-healthcare` · `gpt-6-sol` · `gpt-6.1-sol` · `gpt-6.1-sol-healthcare` · `gpt-6.1-terra` · `gpt-6.1-terra-healthcare` · `gpt-6.2-astra` · `gpt-6.2-astra-healthcare` · `gpt-6.2-sol` · `gpt-6.2-sol-healthcare` · `gpt-6.3-astra` · `gpt-6.3-astra-healthcare` · `gpt-audio-1.5` · `gpt-audio-mini` · `gpt-daybreak-blue-latest` · `gpt-daybreak-red-latest` · `gpt-realtime` · `gpt-realtime-1.5` · `gpt-realtime-2` · `gpt-realtime-2.1` · `gpt-realtime-2.1-mini` · `gpt-realtime-mini` · `mai-thinking-1` · `microsoft/phi-4-mini-instruct` · `microsoft/phi-4-mini-reasoning` · `microsoft/phi-4-multimodal-instruct` · `o1` · `o200k` · `o200k_base` · `o200k_harmony` · `o3` · `o3-pro` · `o4-mini` · `openai` · `openai/gpt-4.1` · `openai/gpt-4.1-mini` · `openai/gpt-4o` · `openai/gpt-4o-2024-08-06` · `openai/gpt-4o-2024-11-20` · `openai/gpt-4o-mini` · `openai/gpt-4o-mini-tts` · `openai/gpt-5` · `openai/gpt-5-mini` · `openai/gpt-5-nano` · `openai/gpt-5-pro` · `openai/gpt-5.1` · `openai/gpt-5.1-codex` · `openai/gpt-5.1-codex-max` · `openai/gpt-5.2` · `openai/gpt-5.2-codex` · `openai/gpt-5.2-pro` · `openai/gpt-5.3-codex` · `openai/gpt-5.4` · `openai/gpt-5.4-mini` · `openai/gpt-5.4-nano` · `openai/gpt-5.4-pro` · `openai/gpt-5.5` · `openai/gpt-5.5-pro` · `openai/gpt-5.6` · `openai/gpt-5.6-luna` · `openai/gpt-5.6-sol` · `openai/gpt-5.6-terra` · `openai/gpt-6-astra` · `openai/gpt-6-astra-healthcare` · `openai/gpt-6-luna` · `openai/gpt-6-luna-healthcare` · `openai/gpt-6-sol` · `openai/gpt-6.1-sol` · `openai/gpt-6.1-sol-healthcare` · `openai/gpt-6.1-terra` · `openai/gpt-6.1-terra-healthcare` · `openai/gpt-6.2-astra` · `openai/gpt-6.2-astra-healthcare` · `openai/gpt-6.2-sol` · `openai/gpt-6.2-sol-healthcare` · `openai/gpt-6.3-astra` · `openai/gpt-6.3-astra-healthcare` · `openai/gpt-audio-1.5` · `openai/gpt-audio-mini` · `openai/gpt-daybreak-blue-latest` · `openai/gpt-daybreak-red-latest` · `openai/gpt-oss-120b` · `openai/gpt-oss-20b` · `openai/gpt-realtime` · `openai/gpt-realtime-1.5` · `openai/gpt-realtime-2` · `openai/gpt-realtime-2.1` · `openai/gpt-realtime-2.1-mini` · `openai/gpt-realtime-mini` · `openai/o1` · `openai/o3` · `openai/o3-pro` · `openai/o4-mini` · `tinker/thinkingmachines/inkling` · `tinker/thinkingmachines/inkling-small`

### cl100k

`cl100k` · `cl100k_base` · `gpt-3.5-turbo` · `gpt-4` · `gpt-4-turbo` · `microsoft/phi-4` · `microsoft/phi-4-reasoning` · `microsoft/phi-4-reasoning-plus` · `openai/gpt-3.5-turbo` · `openai/gpt-4` · `openai/gpt-4-turbo` · `openai/text-embedding-3-large` · `openai/text-embedding-3-small` · `openai/text-embedding-ada-002` · `text-embedding-3-large` · `text-embedding-3-small` · `text-embedding-ada-002`

### claude-legacy

`anthropic/claude-haiku-4-5` · `anthropic/claude-haiku-4-5-20251001` · `anthropic/claude-opus-4-1` · `anthropic/claude-opus-4-5` · `anthropic/claude-opus-4-5-20251101` · `anthropic/claude-opus-4-6` · `anthropic/claude-sonnet-4-20250514` · `anthropic/claude-sonnet-4-5` · `anthropic/claude-sonnet-4-5-20250929` · `anthropic/claude-sonnet-4-6` · `claude-3-5-sonnet` · `claude-3-7-sonnet` · `claude-haiku-4-5` · `claude-haiku-4-5-20251001` · `claude-legacy` · `claude-opus-4` · `claude-opus-4-1` · `claude-opus-4-5` · `claude-opus-4-5-20251101` · `claude-opus-4-6` · `claude-sonnet-4` · `claude-sonnet-4-20250514` · `claude-sonnet-4-5` · `claude-sonnet-4-5-20250929` · `claude-sonnet-4-6`

### claude-modern

`anthropic` · `anthropic/claude-fable-5` · `anthropic/claude-fable-5-1` · `anthropic/claude-fable-5-2` · `anthropic/claude-haiku-5-5` · `anthropic/claude-opus-4-7` · `anthropic/claude-opus-4-8` · `anthropic/claude-opus-5` · `anthropic/claude-opus-5-5` · `anthropic/claude-sonnet-5` · `anthropic/claude-sonnet-5-5` · `claude` · `claude-fable-5` · `claude-fable-5-1` · `claude-fable-5-2` · `claude-haiku-5-5` · `claude-modern` · `claude-opus-4-7` · `claude-opus-4-8` · `claude-opus-5` · `claude-opus-5-5` · `claude-sonnet-5` · `claude-sonnet-5-5`

### gemma3

`gemini-2.0-flash` · `gemini-2.0-flash-001` · `gemini-2.0-flash-lite` · `gemini-2.0-flash-lite-001` · `gemini-2.5` · `gemini-2.5-flash` · `gemini-2.5-flash-image` · `gemini-2.5-flash-lite` · `gemini-2.5-flash-lite-preview-06-17` · `gemini-2.5-flash-preview-04-17` · `gemini-2.5-flash-preview-05-20` · `gemini-2.5-flash-preview-tts` · `gemini-2.5-pro` · `gemini-2.5-pro-exp-03-25` · `gemini-2.5-pro-preview-05-06` · `gemini-2.5-pro-preview-06-05` · `gemini-3` · `gemini-3-flash-preview` · `gemini-3-pro-image` · `gemini-3-pro-preview` · `gemini-3.1-flash-image` · `gemini-3.1-flash-lite-image` · `gemini-3.1-flash-live-preview` · `gemini-3.1-flash-tts-preview` · `gemini-3.6-flash` · `gemini-3.7-flash` · `gemini-3.8-flash` · `gemini-3.8-flash-lite-tts` · `gemini-3.8-flash-tts` · `gemini-3.8-live` · `gemini-3.8-live-extended-thinking` · `gemini-flash-latest` · `gemini-flash-lite-latest` · `gemini-live-2.5-flash` · `gemini-transcribe-1` · `gemini-transcribe-live-1` · `gemma-3` · `gemma3` · `google/gemini-2.0-flash` · `google/gemini-2.0-flash-001` · `google/gemini-2.0-flash-lite` · `google/gemini-2.0-flash-lite-001` · `google/gemini-2.5-flash` · `google/gemini-2.5-flash-image` · `google/gemini-2.5-flash-lite` · `google/gemini-2.5-flash-lite-preview-06-17` · `google/gemini-2.5-flash-preview-04-17` · `google/gemini-2.5-flash-preview-05-20` · `google/gemini-2.5-flash-preview-tts` · `google/gemini-2.5-pro` · `google/gemini-2.5-pro-exp-03-25` · `google/gemini-2.5-pro-preview-05-06` · `google/gemini-2.5-pro-preview-06-05` · `google/gemini-3-flash-preview` · `google/gemini-3-pro-image` · `google/gemini-3-pro-preview` · `google/gemini-3.1-flash-image` · `google/gemini-3.1-flash-lite-image` · `google/gemini-3.1-flash-live-preview` · `google/gemini-3.1-flash-tts-preview` · `google/gemini-3.6-flash` · `google/gemini-3.7-flash` · `google/gemini-3.8-flash` · `google/gemini-3.8-flash-lite-tts` · `google/gemini-3.8-flash-tts` · `google/gemini-3.8-live` · `google/gemini-3.8-live-extended-thinking` · `google/gemini-flash-latest` · `google/gemini-flash-lite-latest` · `google/gemini-live-2.5-flash` · `google/gemini-transcribe-1` · `google/gemini-transcribe-live-1`

### gemma4

`aisingapore/gemma-sea-lion-v5-e2b` · `aisingapore/nemotron-sea-lion-v5-e4b` · `gemini-3.1-flash-lite` · `gemini-3.1-pro-preview` · `gemini-3.1-pro-preview-customtools` · `gemini-3.5-flash` · `gemini-3.5-flash-lite` · `gemini-3.5-live-translate-preview` · `gemini-3.5-transcribe` · `gemini-3.5-transcribe-live` · `gemini-3.5-transcribe-live-preview` · `gemini-3.5-transcribe-preview` · `gemini-pro-latest` · `gemma` · `gemma-4` · `gemma-4-12b-it` · `gemma-4-26b-a4b-it` · `gemma-4-31b-it` · `gemma-4-e2b-it` · `gemma-4-e4b-it` · `gemma4` · `google/embeddinggemma-2` · `google/gemini-3.1-flash-lite` · `google/gemini-3.1-flash-lite-preview` · `google/gemini-3.1-pro-preview` · `google/gemini-3.1-pro-preview-customtools` · `google/gemini-3.5-flash` · `google/gemini-3.5-flash-lite` · `google/gemini-3.5-live-translate-preview` · `google/gemini-3.5-transcribe` · `google/gemini-3.5-transcribe-live` · `google/gemini-3.5-transcribe-live-preview` · `google/gemini-3.5-transcribe-preview` · `google/gemini-pro-latest` · `google/gemma-4-12b-it` · `google/gemma-4-26b-a4b-it` · `google/gemma-4-31b-it` · `google/gemma-4-e2b-it` · `google/gemma-4-e4b-it` · `nvidia/nemotron-3.5-bolt-e4b` · `nvidia/nvidia-nemotron-3.5-bolt-e2b-bf16` · `nvidia/nvidia-nemotron-3.5-bolt-e4b-4gb` · `nvidia/nvidia-nemotron-3.5-bolt-e4b-bf16` · `salesforce-sovereign-intelligence/sov-transcribe-1`

### gemini4

`gemini` · `gemini-4` · `gemini-4-argon` · `gemini-4-carbon` · `gemini-4-hydrogen` · `gemini-4-live` · `gemini-4-live-translate` · `gemini4` · `google` · `google/gemini-4-argon` · `google/gemini-4-carbon` · `google/gemini-4-hydrogen` · `google/gemini-4-live` · `google/gemini-4-live-translate`

### llama3

`deepseek-ai/deepseek-r1-distill-llama-8b` · `llama-3` · `llama-3.1` · `llama-3.3` · `llama3` · `meta-llama/llama-3.1-8b-instruct` · `meta-llama/llama-3.3-70b-instruct` · `meta.llama3-1-70b-instruct-v1:0` · `meta.llama3-1-8b-instruct-v1:0` · `meta.llama3-3-70b-instruct-v1:0` · `nvidia/llama-3.1-nemotron-70b-instruct-hf` · `nvidia/llama-3.1-nemotron-nano-8b-v1` · `nvidia/llama-3.1-nemotron-nano-vl-8b-v1` · `nvidia/llama-3.1-nemotron-safety-guard-8b-v3` · `nvidia/llama-3_1-nemotron-ultra-253b-v1` · `nvidia/llama-3_3-nemotron-super-49b-v1` · `nvidia/llama-embed-nemotron-8b` · `nvidia/llama-nemotron-embed-1b-v2` · `nvidia/llama-nemotron-rerank-1b-v2` · `nvidia/llama3-chatqa-1.5-8b` · `sonar` · `sonar-pro` · `sonar-reasoning-pro`

### llama4

`llama` · `llama-4` · `llama4` · `meta` · `meta-llama/llama-4-maverick-17b-128e-instruct` · `meta-llama/llama-4-scout-17b-16e-instruct` · `meta-models/muse-glimmer-30b` · `meta-models/muse-spark-open-816b-a42b` · `meta.llama4-maverick-17b-instruct-v1:0` · `meta.llama4-scout-17b-instruct-v1:0` · `meta/muse-ember` · `meta/muse-ember-1.1` · `meta/muse-spark-1.1` · `meta/muse-spark-1.2` · `meta/muse-spark-1.2-contributor` · `meta/muse-spark-1.3` · `meta/muse-spark-1.3-contributor` · `meta/muse-wonder` · `muse-ember-1.0` · `muse-ember-1.1` · `muse-spark-1.1` · `muse-spark-1.2` · `muse-spark-1.2-contributor` · `muse-spark-1.3` · `muse-spark-1.3-contributor` · `muse-voice-transcribe-1.0` · `muse-wonder-1.0`

### qwen3

`alibaba-nlp/gte-qwen2-1.5b-instruct` · `alibaba-nlp/gte-qwen2-7b-instruct` · `deepseek-ai/deepseek-r1-distill-qwen-32b` · `jinaai/jina-embeddings-v5-text-small` · `microsoft/fara-7b` · `microsoft/harrier-oss-v1-0.6b` · `mongodb/voyage-4-nano` · `nvidia/canary-qwen-2.5b` · `nvidia/cosmos-reason1-7b` · `nvidia/cosmos-reason2-32b` · `nvidia/nemotron-labs-agent-context-aware-rerank-4b` · `nvidia/nemotron-orchestrator-8b` · `opensearch-project/opensearch-neural-embed-v1` · `qwen-3` · `qwen-audio-3.0-realtime-flash` · `qwen-audio-3.0-realtime-plus` · `qwen-audio-3.1-asr-flash` · `qwen-audio-3.1-realtime-flash` · `qwen-audio-3.1-realtime-plus` · `qwen-audio-3.1-tts-next` · `qwen-flash` · `qwen-flash-character` · `qwen-max` · `qwen-mt-flash` · `qwen-mt-lite` · `qwen-mt-plus` · `qwen-plus` · `qwen-plus-character` · `qwen-plus-character-ja` · `qwen-vl-ocr` · `qwen/qwen2.5-14b-instruct` · `qwen/qwen2.5-72b-instruct` · `qwen/qwen2.5-7b-instruct` · `qwen/qwen2.5-coder-32b-instruct` · `qwen/qwen3-0.6b` · `qwen/qwen3-1.7b` · `qwen/qwen3-14b` · `qwen/qwen3-235b-a22b` · `qwen/qwen3-235b-a22b-instruct-2507` · `qwen/qwen3-30b-a3b` · `qwen/qwen3-30b-a3b-instruct-2507` · `qwen/qwen3-32b` · `qwen/qwen3-4b` · `qwen/qwen3-4b-instruct-2507` · `qwen/qwen3-4b-thinking-2507` · `qwen/qwen3-8b` · `qwen/qwen3-asr-0.6b-hf` · `qwen/qwen3-asr-1.7b-hf` · `qwen/qwen3-coder-30b-a3b-instruct` · `qwen/qwen3-coder-480b-a35b-instruct` · `qwen/qwen3-coder-next` · `qwen/qwen3-embedding-0.6b` · `qwen/qwen3-embedding-4b` · `qwen/qwen3-embedding-8b` · `qwen/qwen3-next-80b-a3b-instruct` · `qwen/qwen3-reranker-0.6b` · `qwen/qwen3-reranker-4b` · `qwen/qwen3-reranker-8b` · `qwen/qwen3-vl-235b-a22b-instruct` · `qwen/qwen3-vl-30b-a3b-instruct` · `qwen/qwen3-vl-8b-instruct` · `qwen/qwen3-vl-embedding-2b` · `qwen/qwen3-vl-embedding-8b` · `qwen/qwen3guard-gen-0.6b` · `qwen/qwq-32b` · `qwen2.5` · `qwen3` · `qwen3-coder-flash` · `qwen3-omni-flash` · `qwen3-omni-flash-realtime-2025-09-15` · `qwen3-vl-30b-a3b` · `qwen3-vl-plus` · `rerank-2.5` · `rerank-2.5-lite` · `rerank-3` · `rerank-3-lite` · `tokyotech-llm/qwen3-swallow-30b-a3b-rl-v0.2` · `tokyotech-llm/qwen3-swallow-32b-rl-v0.2` · `tokyotech-llm/qwen3-swallow-8b-rl-v0.2` · `voyage-3-large` · `voyage-3.5` · `voyage-3.5-lite` · `voyage-4` · `voyage-4-large` · `voyage-4-lite` · `voyage-code-3` · `voyage-code-4` · `voyage-multimodal-3.5`

### qwen3.5

`aisingapore/qwen-sea-lion-v5-27b` · `aisingapore/qwen-sea-lion-v5-397b-a17b-plus` · `aisingapore/qwen-sea-lion-v5-9b` · `apodex-1.1-mini` · `apodex/apodex-1.1-mini` · `athrael-soju/colqwen3.5-4.5b-v4` · `qwen/qwen3.5-0.8b` · `qwen/qwen3.5-27b` · `qwen/qwen3.5-2b` · `qwen/qwen3.5-35b-a3b` · `qwen/qwen3.5-397b-a17b` · `qwen/qwen3.5-4b` · `qwen/qwen3.5-9b` · `qwen/qwen3.6-27b` · `qwen/qwen3.8-2.4t-a95b` · `qwen/qwen3.8-27b` · `qwen/qwen3.8-flash-next` · `qwen3.5` · `qwen3.5-122b-a10b` · `qwen3.5-27b` · `qwen3.5-35b-a3b` · `qwen3.5-397b-a17b` · `qwen3.5-flash` · `qwen3.5-omni-flash` · `qwen3.5-omni-flash-realtime` · `qwen3.5-omni-plus` · `qwen3.5-omni-plus-realtime` · `qwen3.5-plus` · `qwen3.6-27b` · `qwen3.6-35b-a3b` · `qwen3.6-flash` · `qwen3.6-plus` · `qwen3.7-flash` · `qwen3.7-max` · `qwen3.7-plus` · `qwen3.8` · `qwen3.8-flash` · `qwen3.8-max` · `qwen3.8-omni-flash` · `qwen3.8-omni-flash-realtime` · `radixark/daisyrose-27b` · `vultr/vultronretrieverprime-qwen3.5-8b-v2`

### qwen4

`qwen` · `qwen-4` · `qwen/qwen4-35b-a3b` · `qwen4` · `qwen4-35b-a3b` · `qwen4-max`

### deepseek

`deepseek` · `deepseek-ai/deepseek-r1` · `deepseek-ai/deepseek-r1-0528` · `deepseek-ai/deepseek-v3` · `deepseek-ai/deepseek-v3-0324` · `deepseek-ai/deepseek-v3.2` · `deepseek-ai/deepseek-v4-flash` · `deepseek-ai/deepseek-v4-flash-0731` · `deepseek-ai/deepseek-v4-flash-vision-exp` · `deepseek-ai/deepseek-v4-pro` · `deepseek-ai/deepseek-v4-pro-0813` · `deepseek-ai/deepseek-v4.1-flash` · `deepseek-ai/deepseek-v4.1-flash-1017` · `deepseek-chat` · `deepseek-flash` · `deepseek-r1` · `deepseek-reasoner` · `deepseek-v3` · `deepseek-v4` · `deepseek-v4-flash` · `deepseek-v4-flash-vision-exp` · `deepseek-v4-pro` · `microsoft/mai-ds-r1` · `nex-agi/nex-n3-266b-base` · `particle-1` · `particle-ai/particle-1` · `sonar-deep-research`

### mistral-legacy

`mistral-embed` · `mistral-legacy` · `mistralai/mistral-7b-instruct-v0.3` · `mistralai/mixtral-8x7b-instruct-v0.1`

### mistral

`abacusai/smaug-nemotron-3.5` · `abacusai/smaug-nemotron-3.5-nvfp4` · `codestral-2508` · `codestral-latest` · `kt/midm-k-3.0-pro` · `magistral-medium-latest` · `ministral-14b-2512` · `ministral-14b-latest` · `ministral-3b-2512` · `ministral-3b-latest` · `ministral-8b-2512` · `ministral-8b-latest` · `mistral` · `mistral-large-2512` · `mistral-medium-2604` · `mistral-medium-latest` · `mistral-small-2603` · `mistral-small-latest` · `mistralai/devstral-2-123b-instruct-2512` · `mistralai/devstral-small-2-24b-instruct-2512` · `mistralai/magistral-small-2509` · `mistralai/ministral-3-14b-instruct-2512` · `mistralai/ministral-3-14b-reasoning-2512` · `mistralai/ministral-3-3b-instruct-2512` · `mistralai/ministral-3-3b-reasoning-2512` · `mistralai/ministral-3-8b-instruct-2512` · `mistralai/ministral-3-8b-reasoning-2512` · `mistralai/mistral-large-3-675b-instruct-2512` · `mistralai/mistral-medium-3.5-128b` · `mistralai/mistral-multimodal-embed-1b` · `mistralai/mistral-nemo-instruct-2407` · `mistralai/mistral-small-4-119b-2603` · `mistralai/shieldstral-1.0-3b` · `mistralai/voxtral-4b-tts-2603` · `mistralai/voxtral-small-24b-2507` · `nvidia/nemotron-3-embed-1b-bf16` · `nvidia/nemotron-3-embed-8b-bf16` · `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` · `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning-bf16` · `nvidia/nemotron-3-ultra-550b-a55b` · `nvidia/nemotron-3.5-content-safety` · `nvidia/nemotron-3.5-embed-1b-bf16` · `nvidia/nemotron-3.5-embed-8b-bf16` · `nvidia/nemotron-3.5-lightning-30b-a3b` · `nvidia/nemotron-3.5-rerank-1b-bf16` · `nvidia/nemotron-3.5-rerank-8b-bf16` · `nvidia/nemotron-3.5-super-vl-120b-a12b` · `nvidia/nemotron-cascade-2-30b-a3b` · `nvidia/nemotron-labs-diffusion-3b` · `nvidia/nemotron-labs-diffusion-8b` · `nvidia/nvidia-nemotron-3-nano-30b-a3b-bf16` · `nvidia/nvidia-nemotron-3-nano-4b-bf16` · `nvidia/nvidia-nemotron-3-super-120b-a12b-bf16` · `nvidia/nvidia-nemotron-3-super-120b-a12b-fp8` · `nvidia/nvidia-nemotron-3-ultra-550b-a55b-bf16` · `nvidia/nvidia-nemotron-3-ultra-550b-a55b-genrm` · `nvidia/nvidia-nemotron-3.5-bolt-74b-a9b-bf16` · `nvidia/nvidia-nemotron-3.5-lightning-30b-a3b-bf16` · `nvidia/nvidia-nemotron-3.5-super-vl-120b-a12b-bf16` · `nvidia/nvidia-nemotron-3.5-super-vl-120b-a12b-nvfp4` · `nvidia/nvidia-nemotron-3.5-transcribe-30b-a4b` · `nvidia/nvidia-nemotron-labs-dory1.0-4b-bf16` · `voxtral-mini-transcribe-3` · `voxtral-mini-transcribe-3-0` · `voxtral-mini-transcribe-latest` · `voxtral-mini-tts-2603` · `voxtral-small-2507` · `voxtral-small-latest` · `voxtral-small-transcribe-3` · `voxtral-small-transcribe-3-0` · `voxtral-small-transcribe-latest`

### kimi

`kimi` · `kimi-k2.6` · `kimi-k2.7-code` · `kimi-k2.7-code-highspeed` · `kimi-k3` · `kimi-k3.1-pro` · `kimi-k3.1-pro-highspeed` · `moonshot` · `moonshotai/kimi-k2.6` · `moonshotai/kimi-k2.7-code` · `moonshotai/kimi-k3` · `moonshotai/kimi-k3.1-pro`

### glm5

`glm` · `glm-4.7-flash` · `glm-4.7-flashx` · `glm-5` · `glm-5-turbo` · `glm-5.1` · `glm-5.2` · `glm-5.3` · `glm-5.3-flash` · `glm-5.3-flashx` · `glm-5.3-flashx-legal` · `glm-5.4` · `glm5` · `zai-org/glm-5` · `zai-org/glm-5.1` · `zai-org/glm-5.2` · `zai-org/glm-5.3` · `zai-org/glm-5.3-flash`

### grok

`grok` · `grok-4.5` · `grok-4.6` · `grok-4.7` · `xai` · `xai/grok-4.5` · `xai/grok-4.6` · `xai/grok-4.7`

### minimax

`minimax` · `minimax-m2` · `minimax-m2.1` · `minimax-m2.5` · `minimax-m2.5-highspeed` · `minimax-m2.7` · `minimax-m2.7-highspeed` · `minimax-m3` · `minimax-m3.1-flash` · `minimax-m4` · `minimaxai/minimax-m2` · `minimaxai/minimax-m2.1` · `minimaxai/minimax-m2.5` · `minimaxai/minimax-m2.7` · `minimaxai/minimax-m3` · `minimaxai/minimax-m3.1-flash`

### command-a

`c4ai-aya-expanse-32b` · `c4ai-aya-vision-32b` · `coherelabs/cohere-transcribe-03-2026` · `command-a` · `command-a-03-2025` · `command-a-reasoning-08-2025` · `command-a-translate-08-2025` · `command-a-vision-07-2025` · `command-r-08-2024` · `command-r-plus-08-2024` · `command-r7b-12-2024` · `command-r7b-arabic-02-2025` · `tiny-aya-earth` · `tiny-aya-fire` · `tiny-aya-global` · `tiny-aya-water`

### command-a-plus

`amazon.nova-2-lite-v1:0` · `cohere` · `coherelabs/command-a-plus-05-2026-bf16` · `coherelabs/north-mini-code-1.0` · `command` · `command-a-plus` · `command-a-plus-05-2026` · `north-mini-code-1-0` · `north-mini-code-1.0` · `north-small-translate-09-2026` · `north-small-translate-1.0`

### mistral-large

`mistral-large` · `mistral-large-4` · `mistral-large-latest` · `mistralai/mistral-large-4-0` · `mistralai/mistral-large-4-1t-a52b`

### glm4

`glm-4` · `glm-4-32b-0414-128k` · `glm-4.5` · `glm-4.5-air` · `glm-4.5-flash` · `glm-4.5v` · `glm-4.6` · `glm-4.6v` · `glm-4.6v-flash` · `glm-4.7` · `glm-5v-turbo` · `glm4` · `zai-org/glm-4.5` · `zai-org/glm-4.5-air` · `zai-org/glm-4.6` · `zai-org/glm-4.7`

### grok-early

`grok-4.20-0309-non-reasoning` · `grok-4.20-0309-reasoning` · `grok-4.20-multi-agent-0309` · `grok-4.3` · `grok-early` · `xai/grok-4.20-0309-non-reasoning` · `xai/grok-4.20-0309-reasoning` · `xai/grok-4.20-multi-agent-0309` · `xai/grok-4.3`

### gemma2

`gemini-4-neon` · `gemini-embedding-001` · `gemini-embedding-2` · `gemma2` · `google/gemini-4-neon` · `google/gemini-embedding-001` · `google/gemini-embedding-2`

### mistral-small-3.1

`mistral-small-3.1` · `mistralai/mistral-small-3.1-24b-instruct-2503`
