# Model inventory

The [catalog](../data/models.json) lists 772 model IDs, including named aliases. The [artifact manifest](../data/artifacts.json) has 468 pins with 221 distinct SHA-256 digests. [Resolve a model ID](application.md#resolve-a-model-id) · [How to interpret counts](coverage.md)

[By provider](#text) · [Audio](#audio) · [Embeddings](#embeddings) · [Rerankers](#rerankers) · [Single-user prompts](#single-user-prompts)

| Raw text method | IDs |
| --- | ---: |
| Bundled exact encoding | 42 |
| Exact with installed tokenizer | 476 |
| Claude reconstruction | 20 |
| SDK or checkpoint reference | 92 |
| Inferred tokenizer or configuration | 100 |
| Measured o200k_base estimate | 8 |
| Generic estimate | 34 |

| Additional capabilities (can overlap) | IDs |
| --- | ---: |
| Image | 250 |
| Dedicated video rule | 50 |
| Audio | 118 |
| PDF | 89 |
| Embedding | 104 |
| Reranking | 23 |
| Single-user prompt | 252 |
| Bundled pricing | 270 |
| Long-context pricing | 47 |

## Audio

Rules apply to a single contiguous clip. [Units, sources and limits](studies/speech-and-frontier.md)

| Identifier | Audio input | Audio output |
| --- | --- | --- |
| `BreezeBlue/Breeze-TTS-2` | 16-codebook frames per 1,920 samples at 24 kHz | 16-codebook frames per 1,920 samples at 24 kHz |
| `CohereLabs/cohere-transcribe-03-2026` | Valid encoder positions per 16 kHz chunk up to 35 s | — |
| `Qwen/Qwen3-ASR-0.6B-hf` | Encoder positions | — |
| `Qwen/Qwen3-ASR-1.7B-hf` | Encoder positions | — |
| `XiaomiMiMo/MiMo-V2.6-Flash-RL` | SGLang audio patch positions at 24 kHz | — |
| `XiaomiMiMo/MiMo-V2.6-Pro-RL` | SGLang audio patch positions at 24 kHz | — |
| `aisingapore/Gemma-SEA-LION-v5-E2B` | Audio placeholder positions, truncated at 30 s | — |
| `bosonai/higgs-audio-v3-tts-4b` | — | Estimated output codec frames, 25/s with eight codebooks |
| `bosonai/higgs-tts-3-4b` | — | Estimated output codec frames, 25/s with eight codebooks |
| `distil-whisper/distil-large-v3` | 1,500 encoder positions per submitted window of up to 30 s | — |
| `distil-whisper/distil-large-v3.5` | 1,500 encoder positions per submitted window of up to 30 s | — |
| `fishaudio/drama-3` | Semantic codec frames | Semantic codec frames |
| `fishaudio/s2-pro` | Semantic codec frames | Semantic codec frames |
| `gemini-2.5-flash` | Gemini Developer API, 32 tokens/s | — |
| `gemini-2.5-flash-lite` | Gemini Developer API, 32 tokens/s | — |
| `gemini-2.5-flash-preview-tts` | — | 25 tokens/s |
| `gemini-2.5-pro` | Gemini Developer API, 32 tokens/s | — |
| `gemini-3-flash-preview` | 25 tokens/s | — |
| `gemini-3-pro-preview` | 25 tokens/s | — |
| `gemini-3.1-flash-lite` | 25 tokens/s | — |
| `gemini-3.1-flash-live-preview` | 25 tokens/s | 25 tokens/s |
| `gemini-3.1-flash-tts-preview` | — | 25 tokens/s |
| `gemini-3.1-pro-preview` | 25 tokens/s | — |
| `gemini-3.1-pro-preview-customtools` | 25 tokens/s | — |
| `gemini-3.5-flash` | 25 tokens/s | — |
| `gemini-3.5-flash-lite` | 25 tokens/s | — |
| `gemini-3.5-live-translate-preview` | 25 tokens/s | 25 tokens/s |
| `gemini-3.5-transcribe` | 25 tokens/s | — |
| `gemini-3.5-transcribe-live` | 25 tokens/s | — |
| `gemini-3.5-transcribe-live-preview` | 25 tokens/s | — |
| `gemini-3.5-transcribe-preview` | 25 tokens/s | — |
| `gemini-3.6-flash` | 25 tokens/s | — |
| `gemini-3.7-flash` | 25 tokens/s | — |
| `gemini-3.8-flash` | 25 tokens/s | — |
| `gemini-3.8-flash-lite-tts` | — | 25 tokens/s |
| `gemini-3.8-flash-tts` | — | 25 tokens/s |
| `gemini-3.8-live` | 25 tokens/s | 25 tokens/s |
| `gemini-3.8-live-extended-thinking` | 25 tokens/s | 25 tokens/s |
| `gemini-4-argon` | 25 tokens/s | — |
| `gemini-4-carbon` | 25 tokens/s | — |
| `gemini-4-hydrogen` | 25 tokens/s | — |
| `gemini-4-live` | 25 tokens/s | 25 tokens/s |
| `gemini-4-live-translate` | 25 tokens/s | 25 tokens/s |
| `gemini-4-neon` | 25 tokens/s | — |
| `gemini-embedding-2` | 25 tokens/s, up to 180 s | — |
| `gemini-flash-latest` | Gemini Developer API, 32 tokens/s | — |
| `gemini-flash-lite-latest` | Gemini Developer API, 32 tokens/s | — |
| `gemini-pro-latest` | Gemini Developer API, 32 tokens/s | — |
| `gemini-transcribe-1` | 25 tokens/s | — |
| `gemini-transcribe-live-1` | 25 tokens/s | — |
| `gemma-4-12b-it` | One audio placeholder per 640 samples at 16 kHz, rounded up, up to 30 s | — |
| `gemma-4-e2b-it` | Audio placeholder positions, truncated at 30 s | — |
| `gemma-4-e4b-it` | Audio placeholder positions, truncated at 30 s | — |
| `google/gemma-4-12B-it` | One audio placeholder per 640 samples at 16 kHz, rounded up, up to 30 s | — |
| `google/gemma-4-E2B-it` | Audio placeholder positions, truncated at 30 s | — |
| `google/gemma-4-E4B-it` | Audio placeholder positions, truncated at 30 s | — |
| `gpt-4o-mini-tts` | — | 25 tokens/s |
| `gpt-6.3-astra` | Estimated 10 context tokens/s, billed at twice the count | — |
| `gpt-audio-1.5` | — | 20 tokens/s |
| `gpt-audio-mini` | — | 20 tokens/s |
| `gpt-realtime` | 10 tokens/s | 20 tokens/s |
| `gpt-realtime-1.5` | 10 tokens/s | 20 tokens/s |
| `gpt-realtime-2` | 10 tokens/s | 20 tokens/s |
| `gpt-realtime-2.1` | 10 tokens/s | 20 tokens/s |
| `gpt-realtime-2.1-mini` | 10 tokens/s | 20 tokens/s |
| `gpt-realtime-mini` | 10 tokens/s | 20 tokens/s |
| `gradium/phonon-31m-en` | — | Estimated generated latent frames, 12.5/s |
| `inclusionAI/Ming-3.0-tts-0.5B` | continuous latent positions per 3,528 samples at 44.1 kHz | continuous latent positions per 3,528 samples at 44.1 kHz |
| `inclusionAI/Ming-3.0-tts-tiny` | — | continuous latent positions per 3,528 samples at 44.1 kHz |
| `kakaocorp/kanana-2-o-1.3b` | Estimated 16 kHz audio placeholders including delimiters | — |
| `meta-models/Muse-Spark-Open-816B-A42B` | One audio position per 1,920 samples at 24 kHz, rounded up | — |
| `microsoft/Phi-4-multimodal-instruct` | One placeholder per eight complete 25 ms windows at a 10 ms hop, rounded up (16 kHz) | — |
| `microsoft/VibeVoice-ASR-HF` | Acoustic span at 24 kHz including both delimiters, duration text separate | — |
| `mimo-v2.6-flash` | SGLang audio patch positions at 24 kHz | — |
| `mimo-v2.6-pro` | SGLang audio patch positions at 24 kHz | — |
| `mimo-v2.6-pro-ultraspeed` | SGLang audio patch positions at 24 kHz | — |
| `mistralai/Voxtral-4B-TTS-2603` | 24 kHz voice reference placeholders with boundary markers | Estimated semantic frames, 12.5/s |
| `mistralai/Voxtral-Small-24B-2507` | 375 positions per padded 30 s chunk | — |
| `muse-voice-transcribe-1.0` | One acoustic token per 80 ms at 24 kHz, partial final chunk estimated | — |
| `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` | One input position per eight complete 10 ms mel frames, final group rounded up | — |
| `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | Estimated centered Parakeet placeholders at 16 kHz | — |
| `nvidia/audio-flamingo-3-hf` | Pooled audio placeholders at 16 kHz, capped at 10 min | — |
| `nvidia/audio-flamingo-next-hf` | Pooled audio placeholders and two markers at 16 kHz, capped at 30 min | — |
| `nvidia/canary-1b-v2` | Canary encoder positions at 16 kHz | — |
| `nvidia/canary-qwen-2.5b` | Canary audio context positions with NeMo 2.5, minimum 320 samples at 16 kHz | — |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Estimated centered Parakeet placeholders at 16 kHz | — |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | Whole-clip causal encoder positions at 16 kHz, without chunk overlap | — |
| `nvidia/nemotron-speech-streaming-en-0.6b` | Whole-clip causal encoder positions at 16 kHz, without chunk overlap | — |
| `nvidia/parakeet-tdt-0.6b-v2` | Valid encoder positions, checkpoint NeMo frontend | — |
| `nvidia/parakeet-tdt-0.6b-v3` | Valid encoder positions, checkpoint Transformers frontend | — |
| `openai/whisper-large-v2` | 1,500 encoder positions per submitted window of up to 30 s | — |
| `openai/whisper-large-v3` | 1,500 encoder positions per submitted window of up to 30 s | — |
| `openai/whisper-large-v3-turbo` | 1,500 encoder positions per submitted window of up to 30 s | — |
| `qwen-audio-3.0-realtime-flash` | 12.5 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen-audio-3.0-realtime-plus` | 12.5 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen-audio-3.1-asr-flash` | Estimated audio positions, 12.5/s up to five minutes | — |
| `qwen-audio-3.1-realtime-flash` | 12.5 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen-audio-3.1-realtime-plus` | 12.5 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen-audio-3.1-tts-next` | — | 200 tokens/s of original generated audio |
| `qwen3-omni-flash` | 12.5 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen3-omni-flash-realtime-2025-09-15` | 12.5 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen3.5-omni-flash` | 7 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen3.5-omni-flash-realtime` | 7 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen3.5-omni-plus` | 7 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen3.5-omni-plus-realtime` | 7 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `qwen3.8-omni-flash` | 7 tokens/s, 1 s minimum | — |
| `qwen3.8-omni-flash-realtime` | 7 tokens/s, 1 s minimum | 12.5 tokens/s, 1 s minimum |
| `salesforce-sovereign-intelligence/SOV-Transcribe-1` | 375 positions per 30 s window, one window minimum | — |
| `stepaudio-3-gen-preview` | Estimated temporal audio positions, 12.5/s | Estimated temporal audio positions, 12.5/s |
| `voxtral-mini-transcribe-3` | Estimated audio positions, 12.5/s | — |
| `voxtral-mini-transcribe-3-0` | Estimated audio positions, 12.5/s | — |
| `voxtral-mini-transcribe-latest` | Estimated audio positions, 12.5/s | — |
| `voxtral-mini-tts-2603` | 24 kHz voice reference placeholders with boundary markers | Estimated semantic frames, 12.5/s |
| `voxtral-small-2507` | 375 positions per padded 30 s chunk | — |
| `voxtral-small-latest` | 375 positions per padded 30 s chunk | — |
| `voxtral-small-transcribe-3` | Estimated audio positions, 12.5/s | — |
| `voxtral-small-transcribe-3-0` | Estimated audio positions, 12.5/s | — |
| `voxtral-small-transcribe-latest` | Estimated audio positions, 12.5/s | — |

## Embeddings

One row per model ID. The maximum input column shows a separate local budget when one is recorded. [Counting conventions and sources](multimodal.md) · [Korean embedding limits](studies/korean-tokenizers.md#embedding-limits)

| Identifier | Context | Maximum input | Image | Video | Audio input | PDF |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Alibaba-NLP/gte-Qwen2-1.5B-instruct` | 32768 | 32000 | — | — | — | — |
| `Alibaba-NLP/gte-Qwen2-7B-instruct` | 32768 | 32000 | — | — | — | — |
| `Alibaba-NLP/gte-multilingual-base` | 8192 | 8190 | — | — | — | — |
| `BAAI/bge-base-en-v1.5` | 512 | 510 | — | — | — | — |
| `BAAI/bge-large-en-v1.5` | 512 | 510 | — | — | — | — |
| `BAAI/bge-m3` | 8192 | 8190 | — | — | — | — |
| `BAAI/bge-small-en-v1.5` | 512 | 510 | — | — | — | — |
| `CohereLabs/Cohere-embed-english-v3.0` | 512 | 510 | — | — | — | — |
| `CohereLabs/Cohere-embed-multilingual-v3.0` | 512 | 510 | — | — | — | — |
| `MongoDB/voyage-4-nano` | 32768 | 32768 | — | — | — | — |
| `NGA-KR/ko-embed-midm` | 512 | 512 | — | — | — | — |
| `Qwen/Qwen3-Embedding-0.6B` | 32768 | 32767 | — | — | — | — |
| `Qwen/Qwen3-Embedding-4B` | 32768 | 32767 | — | — | — | — |
| `Qwen/Qwen3-Embedding-8B` | 32768 | 32767 | — | — | — | — |
| `Qwen/Qwen3-VL-Embedding-2B` | 32768 | 8172 | `qwen_vl_embedding` | `qwen_vl_embedding` | — | — |
| `Qwen/Qwen3-VL-Embedding-8B` | 32768 | 8172 | `qwen_vl_embedding` | `qwen_vl_embedding` | — | — |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | 8192 | 8190 | — | — | — | — |
| `UCSC-VLAA/OpenEmbed-0.8B` | 262144 | 262143 | `open_embed` | — | — | — |
| `UCSC-VLAA/OpenEmbed-2B` | 262144 | 262143 | `open_embed` | — | — | — |
| `UCSC-VLAA/OpenEmbed-4B` | 262144 | 262143 | `open_embed` | — | — | — |
| `UCSC-VLAA/OpenEmbed-9B` | 262144 | 262143 | `open_embed` | — | — | — |
| `athrael-soju/ColQwen3.5-4.5B-v4` | 262144 | — | — | — | — | — |
| `dragonkue/BGE-m3-ko` | 8192 | 8190 | — | — | — | — |
| `dragonkue/multilingual-e5-small-ko-v2` | 512 | 510 | — | — | — | — |
| `dragonkue/snowflake-arctic-embed-l-v2.0-ko` | 8192 | 8190 | — | — | — | — |
| `embed-v4.0` | 128000 | 128000 | `cohere_embed` | — | — | — |
| `embed-v5.0-fast` | 128000 | 128000 | `cohere_embed` | — | — | — |
| `embed-v5.0-pro` | 128000 | 128000 | `cohere_embed` | — | — | — |
| `gemini-embedding-001` | 2048 | — | — | — | — | — |
| `gemini-embedding-2` | 8192 | — | `gemini_embedding` | `gemini_embedding` | `gemini_embedding` | `gemini_embedding` |
| `google/embeddinggemma-2` | 8192 | 8190 | `gemma4` | — | — | — |
| `ibm-granite/granite-embedding-311m-multilingual-r2` | 32768 | 32767 | — | — | — | — |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | 32768 | 32766 | — | — | — | — |
| `ibm-granite/granite-embedding-small-english-r2` | 8192 | 8190 | — | — | — | — |
| `intfloat/e5-base-v2` | 512 | 510 | — | — | — | — |
| `intfloat/e5-large-v2` | 512 | 510 | — | — | — | — |
| `intfloat/e5-small-v2` | 512 | 510 | — | — | — | — |
| `intfloat/multilingual-e5-base` | 512 | 510 | — | — | — | — |
| `intfloat/multilingual-e5-large` | 512 | 510 | — | — | — | — |
| `intfloat/multilingual-e5-large-instruct` | 512 | 510 | — | — | — | — |
| `intfloat/multilingual-e5-small` | 512 | 510 | — | — | — | — |
| `jhgan/ko-sbert-nli` | 128 | 126 | — | — | — | — |
| `jhgan/ko-sbert-sts` | 128 | 126 | — | — | — | — |
| `jhgan/ko-sroberta-multitask` | 128 | 126 | — | — | — | — |
| `jinaai/jina-embeddings-v3` | 8192 | 8190 | — | — | — | — |
| `jinaai/jina-embeddings-v4` | 32768 | 32768 | `jina_v4` | — | — | — |
| `jinaai/jina-embeddings-v5-text-small` | 32768 | 32768 | — | — | — | — |
| `kakaocorp/kanana-2-1.3b-embedding` | 4096 | 4095 | — | — | — | — |
| `kakaocorp/kanana-2-3b-embedding` | 4096 | 4095 | — | — | — | — |
| `microsoft/harrier-oss-v1-0.6b` | 32768 | 32767 | — | — | — | — |
| `microsoft/harrier-oss-v1-270m` | 32768 | 32766 | — | — | — | — |
| `microsoft/harrier-oss-v1-27b` | 32768 | 32766 | — | — | — | — |
| `mistral-embed` | 8000 | — | — | — | — | — |
| `mistralai/Mistral-Multimodal-Embed-1B` | — | — | `mistral_embedding` | — | — | — |
| `mixedbread-ai/mxbai-embed-large-v1` | 512 | 510 | — | — | — | — |
| `nlpai-lab/KURE-Sparse-base` | 8192 | 8190 | — | — | — | — |
| `nlpai-lab/KURE-Sparse-nano` | 8192 | 8190 | — | — | — | — |
| `nlpai-lab/KURE-v1` | 8192 | 8190 | — | — | — | — |
| `nlpai-lab/KURE-v2` | — | — | — | — | — | — |
| `nlpai-lab/KURE-v3` | 8192 | 8192 | — | — | — | — |
| `nlpai-lab/KoE5` | 512 | 510 | — | — | — | — |
| `nomic-ai/nomic-embed-text-v1` | 8192 | 8190 | — | — | — | — |
| `nomic-ai/nomic-embed-text-v1.5` | 8192 | 8190 | — | — | — | — |
| `nomic-ai/nomic-embed-text-v2-moe` | 512 | 510 | — | — | — | — |
| `nvidia/NV-Embed-v2` | 32768 | 32767 | — | — | — | — |
| `nvidia/Nemotron-3-Embed-1B-BF16` | 32768 | 32768 | — | — | — | — |
| `nvidia/Nemotron-3-Embed-8B-BF16` | 32768 | 32768 | — | — | — | — |
| `nvidia/Nemotron-3.5-Embed-1B-BF16` | 32768 | 32768 | `nemotron_retrieval` | — | — | — |
| `nvidia/Nemotron-3.5-Embed-8B-BF16` | 32768 | 32768 | `nemotron_retrieval` | — | — | — |
| `nvidia/llama-embed-nemotron-8b` | 32768 | 32767 | — | — | — | — |
| `nvidia/llama-nemotron-embed-1b-v2` | 8192 | 8191 | — | — | — | — |
| `opensearch-project/opensearch-neural-embed-v1` | 8192 | 8191 | — | — | — | — |
| `perplexity-ai/pplx-embed-v1-0.6b` | 32768 | 32000 | — | — | — | — |
| `perplexity-ai/pplx-embed-v1-4b` | 32768 | 32000 | — | — | — | — |
| `perplexity-ai/pplx-embed-v2-context-0.6b` | 262144 | 262144 | — | — | — | — |
| `perplexity-ai/pplx-embed-v2-context-9b` | 262144 | 262144 | — | — | — | — |
| `perplexity-ai/pplx-embed-v2-late-0.6b` | — | — | — | — | — | — |
| `perplexity-ai/pplx-embed-v2-late-9b` | — | — | — | — | — | — |
| `sentence-transformers/all-MiniLM-L12-v2` | 128 | 126 | — | — | — | — |
| `sentence-transformers/all-MiniLM-L6-v2` | 256 | 254 | — | — | — | — |
| `sentence-transformers/all-mpnet-base-v2` | 384 | 382 | — | — | — | — |
| `sentence-transformers/multi-qa-mpnet-base-dot-v1` | 512 | 510 | — | — | — | — |
| `sentence-transformers/paraphrase-MiniLM-L6-v2` | 128 | 126 | — | — | — | — |
| `sentence-transformers/paraphrase-mpnet-base-v2` | 512 | 510 | — | — | — | — |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 128 | 126 | — | — | — | — |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 128 | 126 | — | — | — | — |
| `text-embedding-3-large` | 8191 | — | — | — | — | — |
| `text-embedding-3-small` | 8191 | — | — | — | — | — |
| `text-embedding-ada-002` | 8192 | — | — | — | — | — |
| `thenlper/gte-base` | 512 | 510 | — | — | — | — |
| `thenlper/gte-large` | 512 | 510 | — | — | — | — |
| `thenlper/gte-small` | 512 | 510 | — | — | — | — |
| `voyage-3` | 32000 | 32000 | — | — | — | — |
| `voyage-3-large` | 32000 | 32000 | — | — | — | — |
| `voyage-3.5` | 32000 | 32000 | — | — | — | — |
| `voyage-3.5-lite` | 32000 | 32000 | — | — | — | — |
| `voyage-4` | 32000 | 32000 | — | — | — | — |
| `voyage-4-large` | 32000 | 32000 | — | — | — | — |
| `voyage-4-lite` | 32000 | 32000 | — | — | — | — |
| `voyage-code-3` | 32000 | 32000 | — | — | — | — |
| `voyage-code-4` | 32000 | 32000 | — | — | — | — |
| `voyage-multimodal-3` | 32000 | 32000 | `voyage_multimodal` | — | — | — |
| `voyage-multimodal-3.5` | 32000 | 32000 | `voyage_multimodal` | `voyage_multimodal` | — | — |
| `vultr/VultronRetrieverPrime-Qwen3.5-8B-v2` | 262144 | — | — | — | — | — |

## Rerankers

Use [`rerank_pair`](application.md#reranking) for a text query and one candidate. The window includes all instructions and special tokens. The client or service can impose a lower limit.

| Identifier | Context | Pair format |
| --- | ---: | --- |
| `Alibaba-NLP/gte-multilingual-reranker-base` | 8,192 | `gte_multilingual` |
| `Alibaba-NLP/gte-reranker-modernbert-base` | 8,192 | `gte_modernbert` |
| `BAAI/bge-reranker-v2-m3` | 8,192 | `bge_m3` |
| `Qwen/Qwen3-Reranker-0.6B` | 32,768 | `qwen3_transformers_default` |
| `Qwen/Qwen3-Reranker-4B` | 32,768 | `qwen3_transformers_default` |
| `Qwen/Qwen3-Reranker-8B` | 32,768 | `qwen3_transformers_default` |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | 512 | `mmarco_minilm_v2` |
| `cross-encoder/ms-marco-MiniLM-L12-v2` | 512 | `minilm_v2` |
| `cross-encoder/ms-marco-MiniLM-L2-v2` | 512 | `minilm_v2` |
| `cross-encoder/ms-marco-MiniLM-L4-v2` | 512 | `minilm_v2` |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | 512 | `minilm_v2` |
| `dragonkue/bge-reranker-v2-m3-ko` | 8,192 | `bge_m3` |
| `hindsight-ai/hs-rerank-1` | 8,192 | `hs_rerank_1` |
| `nlpai-lab/KURE-Reranker-base` | 8,192 | `kure_base_default` |
| `nlpai-lab/KURE-Reranker-nano` | 8,192 | `kure_nano` |
| `nvidia/Nemotron-3.5-Rerank-1B-BF16` | 32,768 | `nemotron_3_5_default` |
| `nvidia/Nemotron-3.5-Rerank-8B-BF16` | 32,768 | `nemotron_3_5_default` |
| `nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B` | 32,768 | `nemotron_agent_default` |
| `nvidia/llama-nemotron-rerank-1b-v2` | 8,192 | `llama_nemotron_v2` |
| `rerank-2.5` | 32,000 | `voyage_sum` |
| `rerank-2.5-lite` | 32,000 | `voyage_sum` |
| `rerank-3` | 32,000 | `voyage_sum` |
| `rerank-3-lite` | 32,000 | `voyage_sum` |

## Single-user prompts

These IDs support one text-only user message. Local checkpoints use the documented default generation prompt. Hosted IDs can use measured or reconstructed framing. [Template comparisons](studies/user-messages.md) · [Korean checkpoints](studies/korean-tokenizers.md) · [Microsoft and NVIDIA](studies/microsoft-and-nvidia.md)

- `Amazon-FMR/Ergo`
- `Amazon-FMR/Ergo-bf16`
- `Amazon-FMR/Ergo-mxfp8`
- `CohereLabs/North-Mini-Code-1.0`
- `CohereLabs/command-a-plus-05-2026-bf16`
- `IFM/K2-Horizon-0.9B`
- `IFM/K2-Horizon-3.7B`
- `IFM/K2-Horizon-32B`
- `IFM/K2-Horizon-375B-A23B`
- `IFM/K2-Horizon-7B`
- `IFM/K2-Horizon-MoVA-36B-A4B`
- `K-intelligence/Midm-2.0-Base-Instruct`
- `K-intelligence/Midm-2.0-Mini-Instruct`
- `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct`
- `LGAI-EXAONE/EXAONE-3.5-32B-Instruct`
- `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct`
- `LGAI-EXAONE/EXAONE-4.0-1.2B`
- `LGAI-EXAONE/EXAONE-4.0-32B`
- `LGAI-EXAONE/EXAONE-4.0.1-32B`
- `LGAI-EXAONE/EXAONE-4.5-33B`
- `LGAI-EXAONE/K-EXAONE-2.0-750B-A37B`
- `LGAI-EXAONE/K-EXAONE-236B-A23B`
- `LiquidAI/LFM2.5-24B-A2B`
- `LiquidAI/LFM3-1.7B`
- `MiniMax-M4`
- `Motif-Technologies/Motif-2-12.7B-Instruct`
- `Motif-Technologies/Motif-2-12.7B-Reasoning`
- `Motif-Technologies/Motif-3`
- `Nanbeige/Nanbeige4.3-33B`
- `Nanbeige/Nanbeige4.3-3B`
- `Qwen/Qwen3.5-0.8B`
- `Qwen/Qwen3.5-27B`
- `Qwen/Qwen3.5-2B`
- `Qwen/Qwen3.5-35B-A3B`
- `Qwen/Qwen3.5-397B-A17B`
- `Qwen/Qwen3.5-4B`
- `Qwen/Qwen3.5-9B`
- `Qwen/Qwen3.8-2.4T-A95B`
- `Qwen/Qwen3.8-27B`
- `Qwen/Qwen3.8-Flash-Next`
- `Qwen/Qwen4-35B-A3B`
- `abacusai/Smaug-Nemotron-3.5`
- `abacusai/Smaug-Nemotron-3.5-NVFP4`
- `aisingapore/Gemma-SEA-LION-v5-E2B`
- `aisingapore/Nemotron-SEA-LION-v5-E4B`
- `aisingapore/Qwen-SEA-LION-v5-27B`
- `aisingapore/Qwen-SEA-LION-v5-397B-A17B-Plus`
- `aisingapore/Qwen-SEA-LION-v5-9B`
- `allenai/Molmo2-8B`
- `allenai/Molmo3-8B`
- `allenai/Olmo-3-7B-Instruct`
- `allenai/Olmo-3-7B-Think`
- `allenai/Olmo-3.1-32B-Instruct`
- `allenai/Olmo-3.1-32B-Think`
- `amazon.ergo-1.0`
- `amazon/ergo-1.0`
- `claude-fable-5`
- `claude-fable-5-1`
- `claude-fable-5-2`
- `claude-haiku-4-5`
- `claude-haiku-4-5-20251001`
- `claude-haiku-5-5`
- `claude-opus-4-5`
- `claude-opus-4-5-20251101`
- `claude-opus-4-6`
- `claude-opus-4-7`
- `claude-opus-4-8`
- `claude-opus-5`
- `claude-opus-5-5`
- `claude-sonnet-4-5`
- `claude-sonnet-4-5-20250929`
- `claude-sonnet-4-6`
- `claude-sonnet-5`
- `claude-sonnet-5-5`
- `deepseek-ai/DeepSeek-V4.1-Flash-1017`
- `deepseek-flash`
- `deepseek-v4-flash`
- `gemini-4-argon`
- `gemini-4-carbon`
- `gemini-4-hydrogen`
- `gemma-4-12b-it`
- `gemma-4-26b-a4b-it`
- `gemma-4-31b-it`
- `gemma-4-e2b-it`
- `gemma-4-e4b-it`
- `glm-5.3-flash`
- `glm-5.3-flashx`
- `glm-5.4`
- `global.amazon.ergo-1.0`
- `google/gemma-4-12B-it`
- `google/gemma-4-26B-A4B-it`
- `google/gemma-4-31B-it`
- `google/gemma-4-E2B-it`
- `google/gemma-4-E4B-it`
- `gpt-6-astra`
- `gpt-6-luna`
- `gpt-6-sol`
- `gpt-6.1-sol`
- `gpt-6.1-terra`
- `gpt-6.2-astra`
- `gpt-6.2-sol`
- `gpt-6.3-astra`
- `ibm-granite/granite-4.0-micro`
- `ibm-granite/granite-4.2-30b`
- `ibm-granite/granite-4.2-3b`
- `ibm-granite/granite-4.2-8b`
- `inclusionAI/Ling-3.0-flash-Fin`
- `inclusionAI/Ling-3.0-tiny`
- `inclusionAI/LingSante-3.1-air-VL`
- `inclusionAI/Ring-2.6-1T`
- `kakaocorp/kanana-2-1.3b-instruct`
- `kakaocorp/kanana-2-30b-a3b-instruct-2601`
- `kakaocorp/kanana-2-30b-a3b-thinking-2601`
- `kakaocorp/kanana-2-3b-instruct`
- `kakaocorp/kanana-2-o-1.3b`
- `kimi-k2.6`
- `kimi-k2.7-code`
- `kimi-k2.7-code-highspeed`
- `kimi-k3`
- `kimi-k3.1-pro`
- `kimi-k3.1-pro-highspeed`
- `meta/muse-ember`
- `meta/muse-ember-1.1`
- `meta/muse-wonder`
- `microsoft/Aion-1.0-Instruct-2.3B`
- `microsoft/MAI-DS-R1`
- `microsoft/NextCoder-7B`
- `microsoft/Phi-3-medium-128k-instruct`
- `microsoft/Phi-3-medium-4k-instruct`
- `microsoft/Phi-3-mini-128k-instruct`
- `microsoft/Phi-3-mini-4k-instruct`
- `microsoft/Phi-3.5-MoE-instruct`
- `microsoft/Phi-3.5-mini-instruct`
- `microsoft/Phi-4-mini-instruct`
- `microsoft/Phi-4-mini-reasoning`
- `microsoft/Phi-4-reasoning`
- `microsoft/Phi-4-reasoning-plus`
- `microsoft/Phi-mini-MoE-instruct`
- `microsoft/Phi-tiny-MoE-instruct`
- `microsoft/bitnet-b1.58-2B-4T`
- `microsoft/phi-4`
- `ministral-14b-2512`
- `ministral-14b-latest`
- `ministral-3b-2512`
- `ministral-3b-latest`
- `ministral-8b-2512`
- `ministral-8b-latest`
- `mistral-large-2512`
- `mistral-large-4`
- `mistral-large-latest`
- `mistral-medium-2604`
- `mistral-medium-latest`
- `mistral-small-2603`
- `mistral-small-latest`
- `mistralai/Devstral-Small-2-24B-Instruct-2512`
- `mistralai/Magistral-Small-2509`
- `mistralai/Ministral-3-14B-Instruct-2512`
- `mistralai/Ministral-3-14B-Reasoning-2512`
- `mistralai/Ministral-3-3B-Instruct-2512`
- `mistralai/Ministral-3-3B-Reasoning-2512`
- `mistralai/Ministral-3-8B-Instruct-2512`
- `mistralai/Ministral-3-8B-Reasoning-2512`
- `mistralai/Mistral-Large-3-675B-Instruct-2512`
- `mistralai/Mistral-Large-4-1T-A52B`
- `mistralai/Mistral-Medium-3.5-128B`
- `mistralai/Mistral-Nemo-Instruct-2407`
- `mistralai/Mistral-Small-4-119B-2603`
- `mistralai/Shieldstral-1.0-3B`
- `mistralai/Voxtral-Small-24B-2507`
- `mistralai/mistral-large-4-0`
- `moonshotai/Kimi-K2.6`
- `moonshotai/Kimi-K2.7-Code`
- `moonshotai/Kimi-K3`
- `moonshotai/Kimi-K3.1-Pro`
- `moonshotai/kimi-k2.7-code`
- `moonshotai/kimi-k3.1-pro`
- `naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B`
- `naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B`
- `naver-hyperclovax/HyperCLOVAX-SEED-Think-14B`
- `naver-hyperclovax/HyperCLOVAX-SEED-Think-32B`
- `nvidia/Llama-3.1-Nemotron-70B-Instruct-HF`
- `nvidia/Llama-3.1-Nemotron-Nano-8B-v1`
- `nvidia/Llama-3_1-Nemotron-Ultra-253B-v1`
- `nvidia/Llama-3_3-Nemotron-Super-49B-v1`
- `nvidia/Llama3-ChatQA-1.5-8B`
- `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16`
- `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`
- `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`
- `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8`
- `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`
- `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16`
- `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`
- `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`
- `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`
- `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`
- `nvidia/NVIDIA-Nemotron-Nano-9B-v2`
- `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`
- `nvidia/Nemotron-Cascade-2-30B-A3B`
- `nvidia/Nemotron-Content-Safety-Reasoning-4B`
- `nvidia/Nemotron-Labs-Diffusion-3B`
- `nvidia/Nemotron-Labs-Diffusion-8B`
- `nvidia/Nemotron-Mini-4B-Instruct`
- `nvidia/Nemotron-Orchestrator-8B`
- `nvidia/audio-flamingo-3-hf`
- `nvidia/audio-flamingo-next-hf`
- `nvidia/nemotron-3-ultra-550b-a55b`
- `nvidia/nemotron-3.5-content-safety`
- `nvidia/nemotron-3.5-lightning-30b-a3b`
- `openbmb/MiniCPM5-15B-A2.5B`
- `openbmb/MiniCPM5-1B`
- `openbmb/MiniCPM5-2B`
- `qwen3.5-27b`
- `qwen3.5-35b-a3b`
- `qwen3.5-397b-a17b`
- `qwen3.5-flash`
- `qwen3.6-35b-a3b`
- `qwen3.6-flash`
- `qwen3.6-plus`
- `qwen3.7-flash`
- `qwen3.7-max`
- `qwen3.7-plus`
- `qwen3.8-flash`
- `qwen3.8-max`
- `qwen3.8-omni-flash`
- `qwen4-max`
- `ricursiveAI/Ripple-65B-Preview`
- `sarvamai/sarvam-105b`
- `sarvamai/sarvam-105b-1711-bf16`
- `sarvamai/sarvam-30b`
- `skt/A.X-4.0`
- `skt/A.X-4.0-Light`
- `skt/A.X-K1`
- `skt/A.X-K2`
- `stepfun-ai/Step-5-Preview`
- `stepfun/step-5`
- `swiss-ai/Apertus-70B-Instruct-2509`
- `swiss-ai/Apertus-8B-Instruct-2509`
- `tencent/Hy4`
- `tencent/Hy4-flash`
- `tokyotech-llm/Qwen3-Swallow-30B-A3B-RL-v0.2`
- `tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2`
- `tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2`
- `trillionlabs/Tri-21B-Think`
- `trillionlabs/TxGravity-30B-A5B-Open`
- `upstage/Solar-Open-100B`
- `upstage/Solar-Open2-250B`
- `us.amazon.ergo-1.0`
- `voxtral-small-2507`
- `voxtral-small-latest`
- `zai-org/GLM-5.3-Flash`

## Text

The cohort column marks the 152 IDs that used the generic estimator in 1.1.0. Install the external tokenizer where listed. Diagnostic scores show matches divided by comparisons against an SDK, checkpoint or archived hosted usage. A dash means no result for that comparison. [Diagnostics](studies/diagnostic-validation.md) · [Validation by model](studies/proxy-coverage.md) · [Korean checkpoint study](studies/korean-tokenizers.md)

| Provider or repository namespace | Catalog IDs | Generic estimates |
| --- | ---: | ---: |
| [abacusai](#abacusai) | 2 | 0 |
| [agnes](#agnes) | 1 | 0 |
| [Agnes-AI](#agnes-ai) | 1 | 0 |
| [aisingapore](#aisingapore) | 5 | 0 |
| [alibaba](#alibaba) | 44 | 10 |
| [Alibaba-NLP](#alibaba-nlp) | 5 | 0 |
| [allenai](#allenai) | 6 | 0 |
| [amazon-bedrock](#amazon-bedrock) | 13 | 0 |
| [Amazon-FMR](#amazon-fmr) | 3 | 0 |
| [anthropic](#anthropic) | 20 | 0 |
| [apodex](#apodex) | 2 | 0 |
| [athrael-soju](#athrael-soju) | 1 | 0 |
| [BAAI](#baai) | 5 | 0 |
| [baidu](#baidu) | 1 | 0 |
| [bosonai](#bosonai) | 2 | 0 |
| [BreezeBlue](#breezeblue) | 1 | 0 |
| [cloudflare](#cloudflare) | 1 | 0 |
| [cohere](#cohere) | 23 | 0 |
| [CohereLabs](#coherelabs) | 4 | 0 |
| [cross-encoder](#cross-encoder) | 5 | 0 |
| [deepseek](#deepseek) | 4 | 0 |
| [deepseek-ai](#deepseek-ai) | 14 | 0 |
| [distil-whisper](#distil-whisper) | 2 | 0 |
| [dragonkue](#dragonkue) | 4 | 0 |
| [facebook](#facebook) | 1 | 0 |
| [fishaudio](#fishaudio) | 2 | 0 |
| [google](#google) | 64 | 14 |
| [gradium](#gradium) | 1 | 0 |
| [hindsight-ai](#hindsight-ai) | 1 | 0 |
| [HuggingFaceTB](#huggingfacetb) | 1 | 0 |
| [ibm-granite](#ibm-granite) | 7 | 0 |
| [IFM](#ifm) | 6 | 0 |
| [inclusionAI](#inclusionai) | 11 | 0 |
| [intfloat](#intfloat) | 7 | 0 |
| [jhgan](#jhgan) | 3 | 0 |
| [jinaai](#jinaai) | 3 | 0 |
| [K-intelligence](#k-intelligence) | 2 | 0 |
| [kakaocorp](#kakaocorp) | 8 | 0 |
| [kt](#kt) | 1 | 0 |
| [LGAI-EXAONE](#lgai-exaone) | 9 | 0 |
| [LiquidAI](#liquidai) | 3 | 0 |
| [meta](#meta) | 19 | 1 |
| [meta-llama](#meta-llama) | 4 | 0 |
| [microsoft](#microsoft) | 44 | 0 |
| [minimax](#minimax) | 9 | 0 |
| [MiniMaxAI](#minimaxai) | 6 | 0 |
| [mistral](#mistral) | 27 | 0 |
| [mistralai](#mistralai) | 20 | 0 |
| [mixedbread-ai](#mixedbread-ai) | 1 | 0 |
| [MongoDB](#mongodb) | 5 | 0 |
| [moonshotai](#moonshotai) | 10 | 0 |
| [Motif-Technologies](#motif-technologies) | 3 | 0 |
| [Nanbeige](#nanbeige) | 2 | 0 |
| [naver-hyperclovax](#naver-hyperclovax) | 4 | 0 |
| [nex-agi](#nex-agi) | 1 | 0 |
| [NGA-KR](#nga-kr) | 1 | 0 |
| [nlpai-lab](#nlpai-lab) | 8 | 0 |
| [nomic-ai](#nomic-ai) | 3 | 0 |
| [nvidia](#nvidia) | 66 | 0 |
| [openai](#openai) | 67 | 8 |
| [openbmb](#openbmb) | 3 | 0 |
| [openrouter](#openrouter) | 3 | 0 |
| [opensearch-project](#opensearch-project) | 1 | 0 |
| [particle-ai](#particle-ai) | 2 | 0 |
| [perplexity](#perplexity) | 4 | 0 |
| [perplexity-ai](#perplexity-ai) | 6 | 0 |
| [Qwen](#qwen) | 47 | 0 |
| [RadixArk](#radixark) | 1 | 0 |
| [RecursiveSI](#recursivesi) | 1 | 0 |
| [reflection](#reflection) | 1 | 0 |
| [ricursiveAI](#ricursiveai) | 1 | 0 |
| [salesforce-sovereign-intelligence](#salesforce-sovereign-intelligence) | 1 | 0 |
| [sarvamai](#sarvamai) | 3 | 0 |
| [sentence-transformers](#sentence-transformers) | 8 | 0 |
| [skt](#skt) | 4 | 0 |
| [Snowflake](#snowflake) | 1 | 0 |
| [stepfun](#stepfun) | 2 | 1 |
| [stepfun-ai](#stepfun-ai) | 1 | 0 |
| [swiss-ai](#swiss-ai) | 2 | 0 |
| [tencent](#tencent) | 2 | 0 |
| [thenlper](#thenlper) | 3 | 0 |
| [thinkingmachines](#thinkingmachines) | 4 | 0 |
| [tinker](#tinker) | 4 | 0 |
| [tokyotech-llm](#tokyotech-llm) | 3 | 0 |
| [trillionlabs](#trillionlabs) | 2 | 0 |
| [UCSC-VLAA](#ucsc-vlaa) | 4 | 0 |
| [upstage](#upstage) | 4 | 0 |
| [voyageai](#voyageai) | 11 | 0 |
| [vultr](#vultr) | 1 | 0 |
| [xai](#xai) | 7 | 0 |
| [xiaomi](#xiaomi) | 5 | 0 |
| [XiaomiMiMo](#xiaomimimo) | 1 | 0 |
| [zai](#zai) | 21 | 0 |
| [zai-org](#zai-org) | 9 | 0 |

## abacusai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `abacusai/Smaug-Nemotron-3.5` | reasoning | Published tokenizer | `abacusai/Smaug-Nemotron-3.5` | — | — | — |
| `abacusai/Smaug-Nemotron-3.5-NVFP4` | reasoning | Published tokenizer | `abacusai/Smaug-Nemotron-3.5-NVFP4` | — | — | — |

## agnes

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `agnes-2.5-pro-theta` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Agnes-AI/Agnes-2.5-Pro-Theta/tree/6c06a374dd7f0b0ce254544aebadcf0a4f992b7c) | `Agnes-AI/Agnes-2.5-Pro-Theta` | — | — | — |

## Agnes-AI

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `Agnes-AI/Agnes-2.5-Pro-Theta` | reasoning | Published tokenizer | `Agnes-AI/Agnes-2.5-Pro-Theta` | — | — | — |

## aisingapore

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `aisingapore/Gemma-SEA-LION-v5-E2B` | reasoning | Published tokenizer | `aisingapore/Gemma-SEA-LION-v5-E2B` | — | — | — |
| `aisingapore/Nemotron-SEA-LION-v5-E4B` | reasoning | Published tokenizer | `aisingapore/Nemotron-SEA-LION-v5-E4B` | — | — | — |
| `aisingapore/Qwen-SEA-LION-v5-27B` | reasoning | Published tokenizer | `aisingapore/Qwen-SEA-LION-v5-27B` | — | — | — |
| `aisingapore/Qwen-SEA-LION-v5-397B-A17B-Plus` | reasoning | Published tokenizer | `aisingapore/Qwen-SEA-LION-v5-397B-A17B-Plus` | — | — | — |
| `aisingapore/Qwen-SEA-LION-v5-9B` | reasoning | Published tokenizer | `aisingapore/Qwen-SEA-LION-v5-9B` | — | — | — |

## alibaba

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `qwen-audio-3.0-realtime-flash` | speech_to_speech | Generic estimate | — | — | — | — |
| `qwen-audio-3.0-realtime-plus` | speech_to_speech | Generic estimate | — | — | — | — |
| `qwen-audio-3.1-asr-flash` | speech_recognition | Generic estimate | — | — | — | — |
| `qwen-audio-3.1-realtime-flash` | speech_to_speech | Generic estimate | — | — | — | — |
| `qwen-audio-3.1-realtime-plus` | speech_to_speech | Generic estimate | — | — | — | — |
| `qwen-audio-3.1-tts-next` | speech_synthesis | Generic estimate | — | — | — | — |
| `qwen-flash` | reasoning | [Partially matched family tokenizer](https://github.com/belliedmonkey/belliedmonkey-translator/issues/592#issuecomment-6183546218) | `Qwen/Qwen3-8B` | Yes | — | — |
| `qwen-flash-character` | generation | [Partially matched family tokenizer](https://help.aliyun.com/zh/model-studio/role-play) | `Qwen/Qwen3-8B` | Yes | — | — |
| `qwen-max` | generation | [DashScope SDK reference](https://github.com/dashscope/dashscope-sdk-python/blob/6ecd574b90d3e02a2de3710032616d956fe14733/dashscope/legacy_1x/tokenizers/tokenizer.py) | `Qwen/Qwen-7B-Chat` | Yes | 50/50 | — |
| `qwen-mt-flash` | generation | [Estimate from documented model family](https://docs.qwencloud.com/developer-guides/text-generation/qwen-mt) | `Qwen/Qwen3-8B` | Yes | — | — |
| `qwen-mt-lite` | generation | [Estimate from documented model family](https://docs.qwencloud.com/developer-guides/text-generation/qwen-mt) | `Qwen/Qwen3-8B` | Yes | — | — |
| `qwen-mt-plus` | generation | [Estimate from documented model family](https://docs.qwencloud.com/developer-guides/text-generation/qwen-mt) | `Qwen/Qwen3-8B` | Yes | — | — |
| `qwen-plus` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=qwen%2Fqwen-plus&b=qwen%2Fqwen3-8b) | `Qwen/Qwen3-8B` | Yes | — | 50/50 |
| `qwen-plus-character` | generation | [Inferred family tokenizer](https://help.aliyun.com/zh/model-studio/role-play) | `Qwen/Qwen3-8B` | Yes | — | — |
| `qwen-plus-character-ja` | generation | [Partially matched family tokenizer](https://help.aliyun.com/zh/model-studio/role-play) | `Qwen/Qwen3-8B` | Yes | — | — |
| `qwen-vl-ocr` | generation | [Estimate from documented model family](https://docs.qwencloud.com/developer-guides/multimodal/ocr) | `Qwen/Qwen3-VL-30B-A3B-Instruct` | Yes | — | — |
| `qwen3-coder-flash` | generation | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=qwen%2Fqwen3-coder-flash&b=qwen%2Fqwen3-coder-30b-a3b-instruct) | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | Yes | — | 50/50 |
| `qwen3-omni-flash` | reasoning | [Checkpoint or SDK reference](https://arxiv.org/html/2509.17765v1#S2.SS3) | `Intel/Qwen3-Omni-30B-A3B-Instruct-int4-AutoRound` | Yes | 50/50 | — |
| `qwen3-omni-flash-realtime-2025-09-15` | speech_to_speech | Generic estimate | — | — | — | — |
| `qwen3-vl-30b-a3b` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct/tree/9c4b90e1e4ba969fd3b5378b57d966d725f1b86c) | `Qwen/Qwen3-VL-30B-A3B-Instruct` | Yes | 50/50 | — |
| `qwen3-vl-plus` | reasoning | [Partially matched family tokenizer](https://github.com/agentjido/req_llm/blob/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/zenmux/qwen_qwen3_vl_plus/basic.json) | `Qwen/Qwen3-VL-30B-A3B-Instruct` | Yes | — | — |
| `qwen3.5-122b-a10b` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Qwen/Qwen3.5-122B-A10B/tree/dc4d348443bc740c68e2d77492492c11606384d5) | `Qwen/Qwen3.5-122B-A10B` | Yes | 50/50 | 46/48 |
| `qwen3.5-27b` | reasoning | Published tokenizer | `Qwen/Qwen3.5-27B` | — | — | — |
| `qwen3.5-35b-a3b` | reasoning | Published tokenizer | `Qwen/Qwen3.5-35B-A3B` | — | — | — |
| `qwen3.5-397b-a17b` | reasoning | Published tokenizer | `Qwen/Qwen3.5-397B-A17B` | — | — | — |
| `qwen3.5-flash` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/tree/2508b2437e382c605eb0fc52b83f5545960f6b4a) | `Qwen/Qwen3.5-35B-A3B` | Yes | 50/50 | — |
| `qwen3.5-omni-flash` | generation | [Checkpoint or SDK reference](https://arxiv.org/html/2604.15804v1#S2.SS3) | `Qwen/Qwen3.5-27B` | Yes | 50/50 | — |
| `qwen3.5-omni-flash-realtime` | speech_to_speech | Generic estimate | — | — | — | — |
| `qwen3.5-omni-plus` | generation | [Checkpoint or SDK reference](https://arxiv.org/html/2604.15804v1#S2.SS3) | `Qwen/Qwen3.5-27B` | Yes | 50/50 | — |
| `qwen3.5-omni-plus-realtime` | speech_to_speech | Generic estimate | — | — | — | — |
| `qwen3.5-plus` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/tree/8472618112abcbd45acbcdc58436aff4233c23f7) | `Qwen/Qwen3.5-397B-A17B` | Yes | 50/50 | — |
| `qwen3.6-27b` | reasoning | Published tokenizer | `Qwen/Qwen3.6-27B` | — | — | — |
| `qwen3.6-35b-a3b` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) | `Qwen/Qwen3.6-35B-A3B` | Yes | [50/50 SDK](evidence/renderer-text-results.json) | 46/50 raw · [48/50 framed](studies/prompt-templates.md) |
| `qwen3.6-flash` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=qwen%2Fqwen3.6-flash&b=qwen%2Fqwen3.5-35b-a3b) | `Qwen/Qwen3.5-35B-A3B` | Yes | — | 48/50 raw · [50/50 framed](studies/prompt-templates.md) |
| `qwen3.6-plus` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=qwen%2Fqwen3.6-plus&b=qwen%2Fqwen3.5-35b-a3b) | `Qwen/Qwen3.5-35B-A3B` | Yes | — | 48/50 raw · [50/50 framed](studies/prompt-templates.md) |
| `qwen3.7-flash` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=qwen%2Fqwen3.7-flash&b=qwen%2Fqwen3.5-35b-a3b) | `Qwen/Qwen3.5-35B-A3B` | Yes | — | 48/50 raw · [50/50 framed](studies/prompt-templates.md) |
| `qwen3.7-max` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=qwen%2Fqwen3.7-max&b=qwen%2Fqwen3.5-35b-a3b) | `Qwen/Qwen3.5-35B-A3B` | Yes | — | 48/50 raw · [50/50 framed](studies/prompt-templates.md) |
| `qwen3.7-plus` | reasoning | [Inferred family tokenizer](https://github.com/tokenwaster/llm-testing-public/blob/0edab2520244ef34e1572959d0b3c1be335a46a4/reports/models/qwen3.7-plus.html) | `Qwen/Qwen3.5-35B-A3B` | Yes | — | 48/50 raw · [50/50 framed](studies/prompt-templates.md) |
| `qwen3.8-flash` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/812d96e10a0dd82b69d749e68693698cf6c36daa) | `Qwen/Qwen3.8-Flash-Next` | Yes | [50/50 SDK](evidence/renderer-text-results.json) | 48/50 raw · [50/50 framed](studies/prompt-templates.md) |
| `qwen3.8-max` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/tree/4f885e51d6bbfee5866446d56d3f96f336c39723) | `Qwen/Qwen3.8-2.4T-A95B` | Yes | [50/50 SDK](evidence/renderer-text-results.json) | 48/50 raw · [50/50 framed](studies/prompt-templates.md) |
| `qwen3.8-omni-flash` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=qwen%2Fqwen3.8-omni-flash&b=qwen%2Fqwen3.8-2.4t-a95b) | `Qwen/Qwen3.8-2.4T-A95B` | Yes | — | 45/49 raw · [47/49 framed](studies/prompt-templates.md) |
| `qwen3.8-omni-flash-realtime` | speech_to_speech | Generic estimate | — | — | — | — |
| `qwen4-35b-a3b` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) | `Qwen/Qwen4-35B-A3B` | Yes | 50/50 | — |
| `qwen4-max` | reasoning | [Inferred family tokenizer](https://huggingface.co/datasets/AJ-Gonzalez/qwen4-max-reasoning-250x/tree/5cd665c093f54824bf202f2240e0f6613c468c94) | `Qwen/Qwen4-35B-A3B` | Yes | — | — |

## Alibaba-NLP

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `Alibaba-NLP/gte-Qwen2-1.5B-instruct` | embedding | Published tokenizer | `Alibaba-NLP/gte-Qwen2-1.5B-instruct` | — | — | — |
| `Alibaba-NLP/gte-Qwen2-7B-instruct` | embedding | Published tokenizer | `Alibaba-NLP/gte-Qwen2-7B-instruct` | — | — | — |
| `Alibaba-NLP/gte-multilingual-base` | embedding | Published tokenizer | `Alibaba-NLP/gte-multilingual-base` | — | — | — |
| `Alibaba-NLP/gte-multilingual-reranker-base` | reranking | Published tokenizer | `Alibaba-NLP/gte-multilingual-reranker-base` | — | — | — |
| `Alibaba-NLP/gte-reranker-modernbert-base` | reranking | Published tokenizer | `Alibaba-NLP/gte-reranker-modernbert-base` | — | — | — |

## allenai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `allenai/Molmo2-8B` | generation | Published tokenizer | `allenai/Molmo2-8B` | — | — | — |
| `allenai/Molmo3-8B` | generation | Published tokenizer | `allenai/Molmo3-8B` | — | — | — |
| `allenai/Olmo-3-7B-Instruct` | generation | Published tokenizer | `allenai/Olmo-3-7B-Instruct` | — | — | — |
| `allenai/Olmo-3-7B-Think` | reasoning | Published tokenizer | `allenai/Olmo-3-7B-Think` | — | — | — |
| `allenai/Olmo-3.1-32B-Instruct` | generation | Published tokenizer | `allenai/Olmo-3.1-32B-Instruct` | — | — | — |
| `allenai/Olmo-3.1-32B-Think` | reasoning | Published tokenizer | `allenai/Olmo-3.1-32B-Think` | — | — | — |

## amazon-bedrock

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `amazon.ergo-1.0` | reasoning | Checkpoint or SDK reference | `Amazon-FMR/Ergo` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `amazon.nova-2-lite-v1:0` | reasoning | [Measured Cohere Command A+ estimate](https://github.com/crmne/ruby_llm/tree/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes) | `cohere-public/command-a-plus-05-2026` | Yes | — | 29/50 |
| `amazon.nova-lite-v1:0` | generation | [Partial ASCII digit reconstruction with o200k_base](https://yfarmx.com/api/model-compare?a=amazon%2Fnova-lite-v1&b=openai%2Fgpt-4o) | — | Yes | — | 9/50 |
| `amazon.nova-micro-v1:0` | generation | [Partial ASCII digit reconstruction with o200k_base](https://yfarmx.com/api/model-compare?a=amazon%2Fnova-micro-v1&b=openai%2Fgpt-4o) | — | Yes | — | 9/50 |
| `amazon.nova-pro-v1:0` | generation | [Partial ASCII digit reconstruction with o200k_base](https://yfarmx.com/api/model-compare?a=amazon%2Fnova-pro-v1&b=openai%2Fgpt-4o) | — | Yes | — | 9/50 |
| `amazon/ergo-1.0` | reasoning | [Checkpoint or SDK reference](https://openrouter.ai/amazon/ergo-1.0) | `Amazon-FMR/Ergo` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `global.amazon.ergo-1.0` | reasoning | Checkpoint or SDK reference | `Amazon-FMR/Ergo` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `meta.llama3-1-70b-instruct-v1:0` | generation | [Checkpoint or SDK reference](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html) | `meta-llama/Llama-3.1-70B-Instruct` | Yes | 50/50 | — |
| `meta.llama3-1-8b-instruct-v1:0` | generation | [Checkpoint or SDK reference](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html) | `meta-llama/Llama-3.1-8B-Instruct` | Yes | 50/50 | — |
| `meta.llama3-3-70b-instruct-v1:0` | generation | [Checkpoint or SDK reference](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html) | `meta-llama/Llama-3.3-70B-Instruct` | Yes | 50/50 | — |
| `meta.llama4-maverick-17b-instruct-v1:0` | generation | [Checkpoint or SDK reference](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | Yes | 50/50 | — |
| `meta.llama4-scout-17b-instruct-v1:0` | generation | [Checkpoint or SDK reference](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html) | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | Yes | 50/50 | — |
| `us.amazon.ergo-1.0` | reasoning | Checkpoint or SDK reference | `Amazon-FMR/Ergo` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## Amazon-FMR

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `Amazon-FMR/Ergo` | reasoning | Published tokenizer | `Amazon-FMR/Ergo` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `Amazon-FMR/Ergo-bf16` | reasoning | Published tokenizer | `Amazon-FMR/Ergo-bf16` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `Amazon-FMR/Ergo-mxfp8` | reasoning | Published tokenizer | `Amazon-FMR/Ergo-mxfp8` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## anthropic

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `claude-fable-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-fable-5-1` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-fable-5-2` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-haiku-4-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-haiku-4-5-20251001` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-haiku-5-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-opus-4-1` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-opus-4-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-opus-4-5-20251101` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-opus-4-6` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-opus-4-7` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-opus-4-8` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-opus-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-opus-5-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-sonnet-4-20250514` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-sonnet-4-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-sonnet-4-5-20250929` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-sonnet-4-6` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-sonnet-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |
| `claude-sonnet-5-5` | reasoning | Reconstructed Claude estimate | — | — | — | — |

## apodex

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `apodex-1.1-mini` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/apodex/Apodex-1.1-mini/tree/4e4f109a5e32d1306dc6c75e4995a09c8b881811) | `apodex/Apodex-1.1-mini` | — | — | — |
| `apodex/Apodex-1.1-mini` | reasoning | Published tokenizer | `apodex/Apodex-1.1-mini` | — | — | — |

## athrael-soju

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `athrael-soju/ColQwen3.5-4.5B-v4` | embedding | Published tokenizer | `athrael-soju/ColQwen3.5-4.5B-v4` | — | — | — |

## BAAI

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `BAAI/bge-base-en-v1.5` | embedding | Published tokenizer | `BAAI/bge-base-en-v1.5` | — | — | — |
| `BAAI/bge-large-en-v1.5` | embedding | Published tokenizer | `BAAI/bge-large-en-v1.5` | — | — | — |
| `BAAI/bge-m3` | embedding | Published tokenizer | `BAAI/bge-m3` | — | — | — |
| `BAAI/bge-reranker-v2-m3` | reranking | Published tokenizer | `BAAI/bge-reranker-v2-m3` | — | — | — |
| `BAAI/bge-small-en-v1.5` | embedding | Published tokenizer | `BAAI/bge-small-en-v1.5` | — | — | — |

## baidu

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `baidu/ERNIE-5.5-Flash-Preview` | reasoning | Published tokenizer | `baidu/ERNIE-5.5-Flash-Preview` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## bosonai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `bosonai/higgs-audio-v3-tts-4b` | speech_synthesis | Published tokenizer | `bosonai/higgs-tts-3-4b` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `bosonai/higgs-tts-3-4b` | speech_synthesis | Published tokenizer | `bosonai/higgs-tts-3-4b` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## BreezeBlue

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `BreezeBlue/Breeze-TTS-2` | speech_synthesis | Published tokenizer | `BreezeBlue/Breeze-TTS-2` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## cloudflare

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `moonshotai/kimi-k3.1-pro` | generation | [Checkpoint or SDK reference](https://github.com/cloudflare/cloudflare-docs/blob/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models/moonshotai-kimi-k3.1-pro.json) | `moonshotai/Kimi-K3.1-Pro` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## cohere

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `CohereLabs/cohere-transcribe-03-2026` | speech_recognition | Published tokenizer | `CohereLabs/cohere-transcribe-03-2026` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `c4ai-aya-expanse-32b` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/c4ai-aya-expanse-32b` | Yes | 50/50 | — |
| `c4ai-aya-vision-32b` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/c4ai-aya-vision-32b` | Yes | 50/50 | — |
| `command-a-03-2025` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-a-03-2025` | Yes | 50/50 | — |
| `command-a-plus-05-2026` | reasoning | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-a-plus-05-2026` | Yes | 50/50 | — |
| `command-a-reasoning-08-2025` | reasoning | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-a-reasoning-08-2025` | Yes | 50/50 | — |
| `command-a-translate-08-2025` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-a-translate-08-2025` | Yes | 50/50 | — |
| `command-a-vision-07-2025` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-a-vision-07-2025` | Yes | 50/50 | — |
| `command-r-08-2024` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-r-08-2024` | Yes | 50/50 | 47/49 |
| `command-r-plus-08-2024` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-r-plus-08-2024` | Yes | 50/50 | 47/49 |
| `command-r7b-12-2024` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-r7b-12-2024` | Yes | 50/50 | 48/50 |
| `command-r7b-arabic-02-2025` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/command-r7b-arabic-02-2025` | Yes | 50/50 | — |
| `embed-v4.0` | embedding | Published tokenizer | `cohere-public/embed-v4.0` | — | — | — |
| `embed-v5.0-fast` | embedding | Published tokenizer | `cohere-public/embed-v5.0-fast` | — | — | — |
| `embed-v5.0-pro` | embedding | Published tokenizer | `cohere-public/embed-v5.0-pro` | — | — | — |
| `north-mini-code-1-0` | reasoning | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/north-mini-code-1-0` | Yes | 50/50 | — |
| `north-mini-code-1.0` | reasoning | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/north-mini-code-1.0` | Yes | 50/50 | — |
| `north-small-translate-09-2026` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/north-small-translate-09-2026` | Yes | 50/50 | — |
| `north-small-translate-1.0` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/north-small-translate-1.0` | Yes | 50/50 | — |
| `tiny-aya-earth` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/tiny-aya-earth` | Yes | 50/50 | — |
| `tiny-aya-fire` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/tiny-aya-fire` | Yes | 50/50 | — |
| `tiny-aya-global` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/tiny-aya-global` | Yes | 50/50 | — |
| `tiny-aya-water` | generation | [Published tokenizer](https://docs.cohere.com/docs/tokens-and-tokenizers) | `cohere-public/tiny-aya-water` | Yes | 50/50 | — |

## CohereLabs

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `CohereLabs/Cohere-embed-english-v3.0` | embedding | Published tokenizer | `CohereLabs/Cohere-embed-english-v3.0` | — | — | — |
| `CohereLabs/Cohere-embed-multilingual-v3.0` | embedding | Published tokenizer | `CohereLabs/Cohere-embed-multilingual-v3.0` | — | — | — |
| `CohereLabs/North-Mini-Code-1.0` | reasoning | Published tokenizer | `CohereLabs/North-Mini-Code-1.0` | — | — | — |
| `CohereLabs/command-a-plus-05-2026-bf16` | reasoning | Published tokenizer | `CohereLabs/command-a-plus-05-2026-bf16` | — | — | — |

## cross-encoder

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | reranking | Published tokenizer | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | — | — | — |
| `cross-encoder/ms-marco-MiniLM-L12-v2` | reranking | Published tokenizer | `cross-encoder/ms-marco-MiniLM-L12-v2` | — | — | — |
| `cross-encoder/ms-marco-MiniLM-L2-v2` | reranking | Published tokenizer | `cross-encoder/ms-marco-MiniLM-L2-v2` | — | — | — |
| `cross-encoder/ms-marco-MiniLM-L4-v2` | reranking | Published tokenizer | `cross-encoder/ms-marco-MiniLM-L4-v2` | — | — | — |
| `cross-encoder/ms-marco-MiniLM-L6-v2` | reranking | Published tokenizer | `cross-encoder/ms-marco-MiniLM-L6-v2` | — | — | — |

## deepseek

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `deepseek-flash` | reasoning | [Checkpoint or SDK reference](https://api-docs.deepseek.com/quick_start/pricing/) | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | Yes | [50/50 SDK](evidence/renderer-text-results.json) | — |
| `deepseek-v4-flash` | reasoning | [Checkpoint or SDK reference](https://api-docs.deepseek.com/quick_start/pricing/) | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | — | — | — |
| `deepseek-v4-flash-vision-exp` | reasoning | [Checkpoint or SDK reference](https://api-docs.deepseek.com/quick_start/pricing/) | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | Yes | 50/50 | 50/50 |
| `deepseek-v4-pro` | reasoning | [Checkpoint or SDK reference](https://api-docs.deepseek.com/quick_start/pricing/) | `deepseek-ai/DeepSeek-V4-Pro-0813` | — | — | — |

## deepseek-ai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `deepseek-ai/DeepSeek-R1` | generation | Published tokenizer | `deepseek-ai/DeepSeek-R1` | — | — | — |
| `deepseek-ai/DeepSeek-R1-0528` | reasoning | Published tokenizer | `deepseek-ai/DeepSeek-R1-0528` | — | — | — |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | generation | Published tokenizer | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | — | — | — |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | generation | Published tokenizer | `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | — | — | — |
| `deepseek-ai/DeepSeek-V3` | generation | Published tokenizer | `deepseek-ai/DeepSeek-V3` | — | — | — |
| `deepseek-ai/DeepSeek-V3-0324` | generation | Published tokenizer | `deepseek-ai/DeepSeek-V3-0324` | — | — | — |
| `deepseek-ai/DeepSeek-V3.2` | generation | Published tokenizer | `deepseek-ai/DeepSeek-V3.2` | — | — | — |
| `deepseek-ai/DeepSeek-V4-Flash` | generation | Published tokenizer | `deepseek-ai/DeepSeek-V4-Flash` | — | — | — |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | reasoning | Published tokenizer | `deepseek-ai/DeepSeek-V4-Flash-0731` | — | — | — |
| `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp` | reasoning | Published tokenizer | `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp` | — | — | — |
| `deepseek-ai/DeepSeek-V4-Pro` | generation | Published tokenizer | `deepseek-ai/DeepSeek-V4-Pro` | — | — | — |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | reasoning | Published tokenizer | `deepseek-ai/DeepSeek-V4-Pro-0813` | — | — | — |
| `deepseek-ai/DeepSeek-V4.1-Flash` | reasoning | Published tokenizer | `deepseek-ai/DeepSeek-V4.1-Flash` | — | — | — |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | generation | Published tokenizer | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | — | — | — |

## distil-whisper

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `distil-whisper/distil-large-v3` | speech_recognition | Published tokenizer | `distil-whisper/distil-large-v3` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `distil-whisper/distil-large-v3.5` | speech_recognition | Published tokenizer | `distil-whisper/distil-large-v3.5` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## dragonkue

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `dragonkue/BGE-m3-ko` | embedding | Published tokenizer | `dragonkue/BGE-m3-ko` | — | — | — |
| `dragonkue/bge-reranker-v2-m3-ko` | reranking | Published tokenizer | `dragonkue/bge-reranker-v2-m3-ko` | — | — | — |
| `dragonkue/multilingual-e5-small-ko-v2` | embedding | Published tokenizer | `dragonkue/multilingual-e5-small-ko-v2` | — | — | — |
| `dragonkue/snowflake-arctic-embed-l-v2.0-ko` | embedding | Published tokenizer | `dragonkue/snowflake-arctic-embed-l-v2.0-ko` | — | — | — |

## facebook

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `facebook/bart-large-mnli` | decision | Published tokenizer | `facebook/bart-large-mnli` | — | — | — |

## fishaudio

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `fishaudio/drama-3` | speech_synthesis | Published tokenizer | `fishaudio/drama-3` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `fishaudio/s2-pro` | speech_synthesis | Published tokenizer | `fishaudio/s2-pro` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## google

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `gemini-2.0-flash` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.0-flash-001` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.0-flash-lite` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.0-flash-lite-001` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-flash` | reasoning | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-flash-image` | generation | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=google%2Fgemini-2.5-flash-image&b=google%2Fgemini-2.5-pro) | `google/gemma_pytorch` | Yes | — | 48/50 |
| `gemini-2.5-flash-lite` | reasoning | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-flash-lite-preview-06-17` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-flash-preview-04-17` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-flash-preview-05-20` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-flash-preview-tts` | speech_synthesis | Generic estimate | — | — | — | — |
| `gemini-2.5-pro` | reasoning | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-pro-exp-03-25` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-pro-preview-05-06` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-2.5-pro-preview-06-05` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-3-flash-preview` | reasoning | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-3-pro-image` | reasoning | [Estimate from documented model family](https://blog.google/innovation-and-ai/products/nano-banana-pro/) | `google/gemma_pytorch` | Yes | — | — |
| `gemini-3-pro-preview` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-3.1-flash-image` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=google%2Fgemini-3.1-flash-image&b=google%2Fgemini-2.5-pro) | `google/gemma_pytorch` | Yes | — | 42/44 |
| `gemini-3.1-flash-lite` | reasoning | Checkpoint or SDK reference | `google/gemma-4-E4B-it` | — | — | — |
| `gemini-3.1-flash-lite-image` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=google%2Fgemini-3.1-flash-lite-image&b=google%2Fgemini-2.5-pro) | `google/gemma_pytorch` | Yes | — | 48/50 |
| `gemini-3.1-flash-live-preview` | speech_to_speech | [Estimate from documented model family](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-1-Flash-Audio-Model-Card.pdf) | `google/gemma_pytorch` | Yes | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `gemini-3.1-flash-tts-preview` | speech_synthesis | [Estimate from documented model family](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-1-Flash-Audio-Model-Card.pdf) | `google/gemma_pytorch` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `gemini-3.1-pro-preview` | reasoning | Checkpoint or SDK reference | `google/gemma-4-E4B-it` | — | — | — |
| `gemini-3.1-pro-preview-customtools` | reasoning | [Checkpoint or SDK reference](https://ai.google.dev/gemini-api/docs/pricing) | `google/gemma-4-E4B-it` | Yes | 50/50 | 47/50 |
| `gemini-3.5-flash` | reasoning | Checkpoint or SDK reference | `google/gemma-4-E4B-it` | — | — | — |
| `gemini-3.5-flash-lite` | reasoning | [Inferred family tokenizer](https://ziptools.dev/blog/gemini-token-counter) | `google/gemma-4-31B-it` | Yes | — | 47/50 |
| `gemini-3.5-live-translate-preview` | speech_translation | Generic estimate | — | — | — | — |
| `gemini-3.5-transcribe` | speech_recognition | Generic estimate | — | — | — | — |
| `gemini-3.5-transcribe-live` | speech_recognition | Generic estimate | — | — | — | — |
| `gemini-3.5-transcribe-live-preview` | speech_recognition | Generic estimate | — | — | — | — |
| `gemini-3.5-transcribe-preview` | speech_recognition | Generic estimate | — | — | — | — |
| `gemini-3.6-flash` | reasoning | [Inferred family tokenizer](https://github.com/tokenwaster/llm-testing-public/blob/0edab2520244ef34e1572959d0b3c1be335a46a4/reports/models/gemini-3.6-flash.html) | `google/gemma_pytorch` | Yes | — | 48/50 |
| `gemini-3.7-flash` | reasoning | [Inferred family tokenizer](https://github.com/tokenwaster/llm-testing-public/blob/0edab2520244ef34e1572959d0b3c1be335a46a4/reports/models/gemini-3.7-flash.html) | `google/gemma_pytorch` | Yes | — | 48/50 |
| `gemini-3.8-flash` | reasoning | [Inferred family tokenizer](https://github.com/tokenwaster/llm-testing-public/blob/0edab2520244ef34e1572959d0b3c1be335a46a4/reports/models/gemini-3.8-flash.html) | `google/gemma_pytorch` | Yes | — | 48/50 |
| `gemini-3.8-flash-lite-tts` | speech_synthesis | Generic estimate | — | — | — | — |
| `gemini-3.8-flash-tts` | speech_synthesis | Generic estimate | — | — | — | — |
| `gemini-3.8-live` | speech_to_speech | Generic estimate | — | — | — | — |
| `gemini-3.8-live-extended-thinking` | speech_to_speech | Generic estimate | — | — | — | — |
| `gemini-4-argon` | reasoning | [Partially matched family tokenizer](https://github.com/can1357/oh-my-pi/blob/b086cbe7e3c902ecc0a1f810cc3fe58346e98292/crates/natives/data/README.md) | `can1357/oh-my-pi-gemini4` | Yes | — | 38/50 |
| `gemini-4-carbon` | reasoning | [Partially matched family tokenizer](https://github.com/can1357/oh-my-pi/blob/b086cbe7e3c902ecc0a1f810cc3fe58346e98292/crates/natives/data/README.md) | `can1357/oh-my-pi-gemini4` | Yes | — | — |
| `gemini-4-hydrogen` | reasoning | [Partially matched family tokenizer](https://github.com/can1357/oh-my-pi/blob/b086cbe7e3c902ecc0a1f810cc3fe58346e98292/crates/natives/data/README.md) | `can1357/oh-my-pi-gemini4` | Yes | — | — |
| `gemini-4-live` | speech_to_speech | Generic estimate | — | — | — | — |
| `gemini-4-live-translate` | speech_translation | Generic estimate | — | — | — | — |
| `gemini-4-neon` | reasoning | [Partially matched family tokenizer](https://developers.cloudflare.com/ai/models/google/gemini-4-neon/) | `google/gemma_pytorch-gemma2` | Yes | — | — |
| `gemini-embedding-001` | embedding | [Inferred family tokenizer](https://pedrovidigal.com/ai-operations/05-gemini-embedding-aggregation/) | `google/gemma_pytorch-gemma2` | Yes | — | — |
| `gemini-embedding-2` | embedding | [Inferred family tokenizer](https://github.com/hakari-bench/hakari-bench/blob/8d8c8ee8d608086a0e897979af60e3878c4ccb76/docs/model_specific_benchmarking_notes.md) | `google/gemma_pytorch-gemma2` | Yes | — | — |
| `gemini-flash-latest` | reasoning | [Partially matched family tokenizer](https://github.com/samirrc2/ai-foundation-model-aml-false-positives/tree/ecf29b7a33aefa52c3f29c9dd9c3d2120b84d57f/data/capture) | `google/gemma_pytorch` | Yes | — | — |
| `gemini-flash-lite-latest` | reasoning | [Partially matched family tokenizer](https://github.com/samirrc2/ai-foundation-model-aml-false-positives/tree/ecf29b7a33aefa52c3f29c9dd9c3d2120b84d57f/data/capture) | `google/gemma_pytorch` | Yes | — | — |
| `gemini-live-2.5-flash` | generation | Checkpoint or SDK reference | `google/gemma_pytorch` | — | — | — |
| `gemini-pro-latest` | reasoning | [Configured from gemini-3.1-pro-preview](https://github.com/agentjido/req_llm/tree/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/google/gemini_pro_latest) | `google/gemma-4-E4B-it` | Yes | — | — |
| `gemini-transcribe-1` | speech_recognition | Generic estimate | — | — | — | — |
| `gemini-transcribe-live-1` | speech_recognition | Generic estimate | — | — | — | — |
| `gemma-4-12b-it` | generation | Published tokenizer | `google/gemma-4-12B-it` | — | — | — |
| `gemma-4-26b-a4b-it` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) | `google/gemma-4-26B-A4B-it` | Yes | 50/50 | 48/50 |
| `gemma-4-31b-it` | reasoning | Published tokenizer | `google/gemma-4-31B-it` | — | — | — |
| `gemma-4-e2b-it` | generation | Published tokenizer | `google/gemma-4-E2B-it` | — | — | — |
| `gemma-4-e4b-it` | generation | Published tokenizer | `google/gemma-4-E4B-it` | — | — | — |
| `google/embeddinggemma-2` | embedding | Published tokenizer | `google/embeddinggemma-2` | — | — | — |
| `google/gemma-4-12B-it` | generation | Published tokenizer | `google/gemma-4-12B-it` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `google/gemma-4-26B-A4B-it` | generation | Published tokenizer | `google/gemma-4-26B-A4B-it` | — | — | — |
| `google/gemma-4-31B-it` | generation | Published tokenizer | `google/gemma-4-31B-it` | — | — | — |
| `google/gemma-4-E2B-it` | generation | Published tokenizer | `google/gemma-4-E2B-it` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `google/gemma-4-E4B-it` | generation | Published tokenizer | `google/gemma-4-E4B-it` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## gradium

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `gradium/phonon-31m-en` | speech_synthesis | Published tokenizer | `gradium/phonon-31m-en` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## hindsight-ai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `hindsight-ai/hs-rerank-1` | reranking | Published tokenizer | `hindsight-ai/hs-rerank-1` | — | — | — |

## HuggingFaceTB

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `HuggingFaceTB/SmolLM3-3B` | generation | Published tokenizer | `HuggingFaceTB/SmolLM3-3B` | — | — | — |

## ibm-granite

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `ibm-granite/granite-4.0-micro` | generation | Published tokenizer | `ibm-granite/granite-4.0-micro` | — | — | — |
| `ibm-granite/granite-4.2-30b` | reasoning | Published tokenizer | `ibm-granite/granite-4.2-30b` | — | — | — |
| `ibm-granite/granite-4.2-3b` | reasoning | Published tokenizer | `ibm-granite/granite-4.2-3b` | — | — | — |
| `ibm-granite/granite-4.2-8b` | reasoning | Published tokenizer | `ibm-granite/granite-4.2-8b` | — | — | — |
| `ibm-granite/granite-embedding-311m-multilingual-r2` | embedding | Published tokenizer | `ibm-granite/granite-embedding-311m-multilingual-r2` | — | — | — |
| `ibm-granite/granite-embedding-97m-multilingual-r2` | embedding | Published tokenizer | `ibm-granite/granite-embedding-97m-multilingual-r2` | — | — | — |
| `ibm-granite/granite-embedding-small-english-r2` | embedding | Published tokenizer | `ibm-granite/granite-embedding-small-english-r2` | — | — | — |

## IFM

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `IFM/K2-Horizon-0.9B` | reasoning | Published tokenizer | `IFM/K2-Horizon-0.9B` | — | — | — |
| `IFM/K2-Horizon-3.7B` | reasoning | Published tokenizer | `IFM/K2-Horizon-3.7B` | — | — | — |
| `IFM/K2-Horizon-32B` | reasoning | Published tokenizer | `IFM/K2-Horizon-32B` | — | — | — |
| `IFM/K2-Horizon-375B-A23B` | reasoning | Published tokenizer | `IFM/K2-Horizon-375B-A23B` | — | — | — |
| `IFM/K2-Horizon-7B` | reasoning | Published tokenizer | `IFM/K2-Horizon-7B` | — | — | — |
| `IFM/K2-Horizon-MoVA-36B-A4B` | reasoning | Published tokenizer | `IFM/K2-Horizon-MoVA-36B-A4B` | — | — | — |

## inclusionAI

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `inclusionAI/Ling-3.0-flash` | reasoning | Published tokenizer | `inclusionAI/Ling-3.0-flash` | — | — | — |
| `inclusionAI/Ling-3.0-flash-Fin` | reasoning | Published tokenizer | `inclusionAI/Ling-3.0-flash-Fin` | — | — | — |
| `inclusionAI/Ling-3.0-tiny` | reasoning | Published tokenizer | `inclusionAI/Ling-3.0-tiny` | — | — | — |
| `inclusionAI/Ling-3.1-flash` | reasoning | Published tokenizer | `inclusionAI/Ling-3.1-flash` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `inclusionAI/Ling-3.2-air` | reasoning | Published tokenizer | `inclusionAI/Ling-3.2-air` | — | — | — |
| `inclusionAI/Ling-3.2-flash` | generation | Published tokenizer | `inclusionAI/Ling-3.2-flash` | — | — | — |
| `inclusionAI/LingSante-3.1-air-VL` | reasoning | Published tokenizer | `inclusionAI/LingSante-3.1-air-VL` | — | — | — |
| `inclusionAI/LingSante-3.1-flash` | generation | Published tokenizer | `inclusionAI/LingSante-3.1-flash` | — | — | — |
| `inclusionAI/Ming-3.0-tts-0.5B` | speech_synthesis | Published tokenizer | `inclusionAI/Ming-3.0-tts-0.5B` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `inclusionAI/Ming-3.0-tts-tiny` | speech_synthesis | Published tokenizer | `inclusionAI/Ming-3.0-tts-tiny` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `inclusionAI/Ring-2.6-1T` | reasoning | Published tokenizer | `inclusionAI/Ring-2.6-1T` | — | — | — |

## intfloat

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `intfloat/e5-base-v2` | embedding | Published tokenizer | `intfloat/e5-base-v2` | — | — | — |
| `intfloat/e5-large-v2` | embedding | Published tokenizer | `intfloat/e5-large-v2` | — | — | — |
| `intfloat/e5-small-v2` | embedding | Published tokenizer | `intfloat/e5-small-v2` | — | — | — |
| `intfloat/multilingual-e5-base` | embedding | Published tokenizer | `intfloat/multilingual-e5-base` | — | — | — |
| `intfloat/multilingual-e5-large` | embedding | Published tokenizer | `intfloat/multilingual-e5-large` | — | — | — |
| `intfloat/multilingual-e5-large-instruct` | embedding | Published tokenizer | `intfloat/multilingual-e5-large-instruct` | — | — | — |
| `intfloat/multilingual-e5-small` | embedding | Published tokenizer | `intfloat/multilingual-e5-small` | — | — | — |

## jhgan

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `jhgan/ko-sbert-nli` | embedding | Published tokenizer | `jhgan/ko-sbert-nli` | — | — | — |
| `jhgan/ko-sbert-sts` | embedding | Published tokenizer | `jhgan/ko-sbert-sts` | — | — | — |
| `jhgan/ko-sroberta-multitask` | embedding | Published tokenizer | `jhgan/ko-sroberta-multitask` | — | — | — |

## jinaai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `jinaai/jina-embeddings-v3` | embedding | Published tokenizer | `jinaai/jina-embeddings-v3` | — | — | — |
| `jinaai/jina-embeddings-v4` | embedding | Published tokenizer | `jinaai/jina-embeddings-v4` | — | — | — |
| `jinaai/jina-embeddings-v5-text-small` | embedding | Published tokenizer | `jinaai/jina-embeddings-v5-text-small` | — | — | — |

## K-intelligence

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `K-intelligence/Midm-2.0-Base-Instruct` | generation | Published tokenizer | `K-intelligence/Midm-2.0-Base-Instruct` | — | — | — |
| `K-intelligence/Midm-2.0-Mini-Instruct` | generation | Published tokenizer | `K-intelligence/Midm-2.0-Mini-Instruct` | — | — | — |

## kakaocorp

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `kakaocorp/kanana-2-1.3b-embedding` | embedding | Published tokenizer | `kakaocorp/kanana-2-1.3b-embedding` | — | — | — |
| `kakaocorp/kanana-2-1.3b-instruct` | generation | Published tokenizer | `kakaocorp/kanana-2-1.3b-instruct` | — | — | — |
| `kakaocorp/kanana-2-30b-a3b-instruct-2601` | generation | Published tokenizer | `kakaocorp/kanana-2-30b-a3b-instruct-2601` | — | — | — |
| `kakaocorp/kanana-2-30b-a3b-thinking-2601` | generation | Published tokenizer | `kakaocorp/kanana-2-30b-a3b-thinking-2601` | — | — | — |
| `kakaocorp/kanana-2-3b-embedding` | embedding | Published tokenizer | `kakaocorp/kanana-2-3b-embedding` | — | — | — |
| `kakaocorp/kanana-2-3b-instruct` | generation | Published tokenizer | `kakaocorp/kanana-2-3b-instruct` | — | — | — |
| `kakaocorp/kanana-2-o-1.3b` | generation | Published tokenizer | `kakaocorp/kanana-2-o-1.3b` | — | — | — |
| `kakaocorp/kanana-2-v-decide-3b-2611` | decision | Published tokenizer | `kakaocorp/kanana-2-v-decide-3b-2611` | — | — | — |

## kt

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `kt/midm-k-3.0-pro` | reasoning | [Partially matched family tokenizer](https://github.com/ngvoicu/groundtruth/tree/4e9cc31fb66b01b7e2a6f7ec4bd2781ace806fbc/results/openrouter-2026-11-18) | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | — | — | — |

## LGAI-EXAONE

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` | generation | Published tokenizer | `LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct` | — | — | — |
| `LGAI-EXAONE/EXAONE-3.5-32B-Instruct` | generation | Published tokenizer | `LGAI-EXAONE/EXAONE-3.5-32B-Instruct` | — | — | — |
| `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` | generation | Published tokenizer | `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` | — | — | — |
| `LGAI-EXAONE/EXAONE-4.0-1.2B` | generation | Published tokenizer | `LGAI-EXAONE/EXAONE-4.0-1.2B` | — | — | — |
| `LGAI-EXAONE/EXAONE-4.0-32B` | generation | Published tokenizer | `LGAI-EXAONE/EXAONE-4.0-32B` | — | — | — |
| `LGAI-EXAONE/EXAONE-4.0.1-32B` | generation | Published tokenizer | `LGAI-EXAONE/EXAONE-4.0.1-32B` | — | — | — |
| `LGAI-EXAONE/EXAONE-4.5-33B` | generation | Published tokenizer | `LGAI-EXAONE/EXAONE-4.5-33B` | — | — | — |
| `LGAI-EXAONE/K-EXAONE-2.0-750B-A37B` | generation | Published tokenizer | `LGAI-EXAONE/K-EXAONE-2.0-750B-A37B` | — | — | — |
| `LGAI-EXAONE/K-EXAONE-236B-A23B` | generation | Published tokenizer | `LGAI-EXAONE/K-EXAONE-236B-A23B` | — | — | — |

## LiquidAI

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `LiquidAI/LFM2.5-24B-A2B` | reasoning | Published tokenizer | `LiquidAI/LFM2.5-24B-A2B` | — | — | — |
| `LiquidAI/LFM3-1.7B` | reasoning | Published tokenizer | `LiquidAI/LFM3-1.7B` | — | — | — |
| `LiquidAI/LFM3-VL-2B` | reasoning | Published tokenizer | `LiquidAI/LFM3-VL-2B` | — | — | — |

## meta

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `meta-models/Muse-Glimmer-30B` | reasoning | Published tokenizer | `meta-models/Muse-Glimmer-30B` | — | — | — |
| `meta-models/Muse-Spark-Open-816B-A42B` | reasoning | [Partially matched family tokenizer](https://yfarmx.com/api/model-compare?a=meta%2Fmuse-spark-open&b=openai%2Fgpt-4o) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | [50/50 checkpoint](evidence/featured-text-results.json) | [50/50 hosted](evidence/muse-spark-results.json) |
| `meta/muse-ember` | reasoning | [Partially matched family tokenizer](https://github.com/Ikaleio/lm-detector-collections/releases/tag/archive-2026-12-05) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `meta/muse-ember-1.1` | reasoning | [Partially matched family tokenizer](https://github.com/Ikaleio/lm-detector-collections/releases/tag/muse-ember-1.1-openrouter-meta-low-20261209) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `meta/muse-spark-1.1` | reasoning | [Partially matched family tokenizer](https://yfarmx.com/api/model-compare?a=meta%2Fmuse-spark-1.1&b=openai%2Fgpt-4o) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `meta/muse-spark-1.2` | reasoning | [Partially matched family tokenizer](https://yfarmx.com/api/model-compare?a=meta%2Fmuse-spark-1.2&b=openai%2Fgpt-4o) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `meta/muse-spark-1.2-contributor` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/pricing-rate-limits) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `meta/muse-spark-1.3` | reasoning | [Partially matched family tokenizer](https://yfarmx.com/api/model-compare?a=meta%2Fmuse-spark-1.3&b=openai%2Fgpt-4o) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `meta/muse-spark-1.3-contributor` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/muse-spark) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `meta/muse-wonder` | reasoning | [Partially matched family tokenizer](https://github.com/Ikaleio/lm-detector-collections/releases/tag/archive-2026-12-05) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | [50/50 checkpoint](evidence/featured-text-results.json) | [50/50 hosted](studies/route-framing.md) |
| `muse-ember-1.0` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/muse-ember) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `muse-ember-1.1` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/muse-ember) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `muse-spark-1.1` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/muse-spark) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `muse-spark-1.2` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/muse-spark) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `muse-spark-1.2-contributor` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/pricing-rate-limits) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `muse-spark-1.3` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/muse-spark) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `muse-spark-1.3-contributor` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/pricing-rate-limits) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `muse-voice-transcribe-1.0` | speech_recognition | Generic estimate | — | — | — | — |
| `muse-wonder-1.0` | reasoning | [Estimate from documented model family](https://dev.meta.ai/docs/muse-wonder) | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |

## meta-llama

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `meta-llama/Llama-3.1-8B-Instruct` | generation | Published tokenizer | `meta-llama/Llama-3.1-8B-Instruct` | — | — | — |
| `meta-llama/Llama-3.3-70B-Instruct` | generation | Published tokenizer | `meta-llama/Llama-3.3-70B-Instruct` | — | — | — |
| `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | generation | Published tokenizer | `meta-llama/Llama-4-Maverick-17B-128E-Instruct` | — | — | — |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | generation | Published tokenizer | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | — | — | — |

## microsoft

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `MAI-Thinking-1` | reasoning | Bundled o200k_base | — | — | — | — |
| `microsoft/Aion-1.0-Instruct-2.3B` | generation | Published tokenizer | `microsoft/Aion-1.0-Instruct-2.3B` | — | — | — |
| `microsoft/Fara-7B` | generation | Published tokenizer | `microsoft/Fara-7B` | — | — | — |
| `microsoft/Fara1.5-27B` | generation | Published tokenizer | `microsoft/Fara1.5-27B` | — | — | — |
| `microsoft/Fara1.5-4B` | generation | Published tokenizer | `microsoft/Fara1.5-4B` | — | — | — |
| `microsoft/Fara1.5-9B` | generation | Published tokenizer | `microsoft/Fara1.5-9B` | — | — | — |
| `microsoft/Florence-2-base` | image_to_text | Published tokenizer | `microsoft/Florence-2-base` | — | — | — |
| `microsoft/Florence-2-base-ft` | image_to_text | Published tokenizer | `microsoft/Florence-2-base-ft` | — | — | — |
| `microsoft/Florence-2-large` | image_to_text | Published tokenizer | `microsoft/Florence-2-large` | — | — | — |
| `microsoft/Florence-2-large-ft` | image_to_text | Published tokenizer | `microsoft/Florence-2-large-ft` | — | — | — |
| `microsoft/MAI-DS-R1` | reasoning | Published tokenizer | `microsoft/MAI-DS-R1` | — | — | — |
| `microsoft/NextCoder-7B` | generation | Published tokenizer | `microsoft/NextCoder-7B` | — | — | — |
| `microsoft/Phi-3-medium-128k-instruct` | generation | Published tokenizer | `microsoft/Phi-3-medium-128k-instruct` | — | — | — |
| `microsoft/Phi-3-medium-4k-instruct` | generation | Published tokenizer | `microsoft/Phi-3-medium-4k-instruct` | — | — | — |
| `microsoft/Phi-3-mini-128k-instruct` | generation | Published tokenizer | `microsoft/Phi-3-mini-128k-instruct` | — | — | — |
| `microsoft/Phi-3-mini-4k-instruct` | generation | Published tokenizer | `microsoft/Phi-3-mini-4k-instruct` | — | — | — |
| `microsoft/Phi-3-vision-128k-instruct` | generation | Published tokenizer | `microsoft/Phi-3-vision-128k-instruct` | — | — | — |
| `microsoft/Phi-3.5-MoE-instruct` | generation | Published tokenizer | `microsoft/Phi-3.5-MoE-instruct` | — | — | — |
| `microsoft/Phi-3.5-mini-instruct` | generation | Published tokenizer | `microsoft/Phi-3.5-mini-instruct` | — | — | — |
| `microsoft/Phi-3.5-vision-instruct` | generation | Published tokenizer | `microsoft/Phi-3.5-vision-instruct` | — | — | — |
| `microsoft/Phi-4-mini-instruct` | generation | Published tokenizer | `microsoft/Phi-4-mini-instruct` | — | — | — |
| `microsoft/Phi-4-mini-reasoning` | reasoning | Published tokenizer | `microsoft/Phi-4-mini-reasoning` | — | — | — |
| `microsoft/Phi-4-multimodal-instruct` | generation | Published tokenizer | `microsoft/Phi-4-multimodal-instruct` | — | — | — |
| `microsoft/Phi-4-reasoning` | reasoning | Published tokenizer | `microsoft/Phi-4-reasoning` | — | — | — |
| `microsoft/Phi-4-reasoning-plus` | reasoning | Published tokenizer | `microsoft/Phi-4-reasoning-plus` | — | — | — |
| `microsoft/Phi-mini-MoE-instruct` | generation | Published tokenizer | `microsoft/Phi-mini-MoE-instruct` | — | — | — |
| `microsoft/Phi-tiny-MoE-instruct` | generation | Published tokenizer | `microsoft/Phi-tiny-MoE-instruct` | — | — | — |
| `microsoft/VibeVoice-ASR-HF` | speech_recognition | Published tokenizer | `microsoft/VibeVoice-ASR-HF` | — | — | — |
| `microsoft/bitnet-b1.58-2B-4T` | generation | Published tokenizer | `microsoft/bitnet-b1.58-2B-4T` | — | — | — |
| `microsoft/deberta-v2-xlarge` | decision | Published tokenizer | `microsoft/deberta-v2-xlarge` | — | — | — |
| `microsoft/deberta-v2-xxlarge` | decision | Published tokenizer | `microsoft/deberta-v2-xxlarge` | — | — | — |
| `microsoft/deberta-v3-base` | decision | Published tokenizer | `microsoft/deberta-v3-base` | — | — | — |
| `microsoft/deberta-v3-large` | decision | Published tokenizer | `microsoft/deberta-v3-large` | — | — | — |
| `microsoft/deberta-v3-small` | decision | Published tokenizer | `microsoft/deberta-v3-small` | — | — | — |
| `microsoft/deberta-v3-xsmall` | decision | Published tokenizer | `microsoft/deberta-v3-xsmall` | — | — | — |
| `microsoft/harrier-oss-v1-0.6b` | embedding | Published tokenizer | `microsoft/harrier-oss-v1-0.6b` | — | — | — |
| `microsoft/harrier-oss-v1-270m` | embedding | Published tokenizer | `microsoft/harrier-oss-v1-270m` | — | — | — |
| `microsoft/harrier-oss-v1-27b` | embedding | Published tokenizer | `microsoft/harrier-oss-v1-27b` | — | — | — |
| `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` | decision | Published tokenizer | `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` | — | — | — |
| `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` | decision | Published tokenizer | `microsoft/llmlingua-2-xlm-roberta-large-meetingbank` | — | — | — |
| `microsoft/mdeberta-v3-base` | decision | Published tokenizer | `microsoft/mdeberta-v3-base` | — | — | — |
| `microsoft/phi-1_5` | generation | Published tokenizer | `microsoft/phi-1_5` | — | — | — |
| `microsoft/phi-2` | generation | Published tokenizer | `microsoft/phi-2` | — | — | — |
| `microsoft/phi-4` | generation | Published tokenizer | `microsoft/phi-4` | — | — | — |

## minimax

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `MiniMax-M2` | reasoning | Published tokenizer | `MiniMaxAI/MiniMax-M2` | — | — | — |
| `MiniMax-M2.1` | reasoning | Published tokenizer | `MiniMaxAI/MiniMax-M2.1` | — | — | — |
| `MiniMax-M2.5` | reasoning | Published tokenizer | `MiniMaxAI/MiniMax-M2.5` | — | — | — |
| `MiniMax-M2.5-highspeed` | reasoning | [Checkpoint or SDK reference](https://platform.minimax.io/docs/guides/models-intro) | `MiniMaxAI/MiniMax-M2.5` | Yes | 50/50 | — |
| `MiniMax-M2.7` | reasoning | Published tokenizer | `MiniMaxAI/MiniMax-M2.7` | — | — | — |
| `MiniMax-M2.7-highspeed` | reasoning | [Checkpoint or SDK reference](https://platform.minimax.io/docs/guides/models-intro) | `MiniMaxAI/MiniMax-M2.7` | Yes | 50/50 | — |
| `MiniMax-M3` | reasoning | Published tokenizer | `MiniMaxAI/MiniMax-M3` | — | — | — |
| `MiniMax-M3.1-Flash` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041) | `MiniMaxAI/MiniMax-M3.1-Flash` | Yes | 50/50 | — |
| `MiniMax-M4` | reasoning | [Inferred family tokenizer](https://github.com/MiniMax-AI/MiniMax-Provider-Verifier/tree/a257b11aa77739a3ff046c49299359f13ac9f02b/output-dir/MiniMax-M4) | `MiniMaxAI/MiniMax-M3.1-Flash` | Yes | — | — |

## MiniMaxAI

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `MiniMaxAI/MiniMax-M2` | generation | Published tokenizer | `MiniMaxAI/MiniMax-M2` | — | — | — |
| `MiniMaxAI/MiniMax-M2.1` | generation | Published tokenizer | `MiniMaxAI/MiniMax-M2.1` | — | — | — |
| `MiniMaxAI/MiniMax-M2.5` | generation | Published tokenizer | `MiniMaxAI/MiniMax-M2.5` | — | — | — |
| `MiniMaxAI/MiniMax-M2.7` | generation | Published tokenizer | `MiniMaxAI/MiniMax-M2.7` | — | — | — |
| `MiniMaxAI/MiniMax-M3` | generation | Published tokenizer | `MiniMaxAI/MiniMax-M3` | — | — | — |
| `MiniMaxAI/MiniMax-M3.1-Flash` | reasoning | Published tokenizer | `MiniMaxAI/MiniMax-M3.1-Flash` | — | — | — |

## mistral

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `codestral-2508` | generation | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=mistralai%2Fcodestral-2508&b=mistralai%2Fmistral-large-2512) | `mistralai/Mistral-Large-3-675B-Instruct-2512` | Yes | — | 50/50 |
| `codestral-latest` | generation | [Configured from codestral-2508](https://docs.mistral.ai/models/codestral-25-08) | `mistralai/Mistral-Large-3-675B-Instruct-2512` | Yes | — | — |
| `magistral-medium-latest` | reasoning | [Partially matched family tokenizer](https://docs.mistral.ai/models/magistral-medium-1-2-25-09) | `mistralai/Magistral-Small-2509` | Yes | — | — |
| `ministral-14b-2512` | generation | [Checkpoint or SDK reference](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512/tree/d5c22c88d8d86ab6a1eb7a0a804720a111810dee) | `mistralai/Ministral-3-14B-Instruct-2512` | Yes | 50/50 | 50/50 |
| `ministral-14b-latest` | generation | [Checkpoint or SDK reference](https://docs.mistral.ai/models) | `mistralai/Ministral-3-14B-Instruct-2512` | Yes | 50/50 | — |
| `ministral-3b-2512` | generation | [Checkpoint or SDK reference](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512/tree/d07744a1b69c36ce86636d90ac03c7ca710d40d4) | `mistralai/Ministral-3-3B-Instruct-2512` | Yes | 50/50 | 50/50 |
| `ministral-3b-latest` | generation | [Checkpoint or SDK reference](https://docs.mistral.ai/models) | `mistralai/Ministral-3-3B-Instruct-2512` | Yes | 50/50 | — |
| `ministral-8b-2512` | generation | [Checkpoint or SDK reference](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512/tree/d2ff65a33fc5f72d77a65a2bc366feefd44ca320) | `mistralai/Ministral-3-8B-Instruct-2512` | Yes | 50/50 | 50/50 |
| `ministral-8b-latest` | generation | [Checkpoint or SDK reference](https://docs.mistral.ai/models) | `mistralai/Ministral-3-8B-Instruct-2512` | Yes | 50/50 | — |
| `mistral-embed` | embedding | [Partially matched family tokenizer](https://docs.mistral.ai/inference/embeddings/text-embeddings) | `mistralai/mistral-common-v1` | Yes | — | — |
| `mistral-large-2512` | generation | [Checkpoint or SDK reference](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/tree/51330c9da67945183568346369a07be224e5e1b0) | `mistralai/Mistral-Large-3-675B-Instruct-2512` | Yes | 50/50 | 50/50 |
| `mistral-large-4` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/tree/6c0166e17ab8a3d504ff1553804abec9fb0993dc) | `mistralai/Mistral-Large-4-1T-A52B` | Yes | 50/50 | — |
| `mistral-large-latest` | reasoning | [Checkpoint or SDK reference](https://docs.mistral.ai/models) | `mistralai/Mistral-Large-4-1T-A52B` | Yes | 50/50 | — |
| `mistral-medium-2604` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B/tree/ff62230e1c990bdf05bbf6efa1c73fefe094ebf4) | `mistralai/Mistral-Medium-3.5-128B` | Yes | 50/50 | — |
| `mistral-medium-latest` | reasoning | [Checkpoint or SDK reference](https://docs.mistral.ai/models) | `mistralai/Mistral-Medium-3.5-128B` | Yes | 50/50 | — |
| `mistral-small-2603` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/7ecb947bde3885a67436a956c76681660eb32456) | `mistralai/Mistral-Small-4-119B-2603` | Yes | 50/50 | 50/50 |
| `mistral-small-latest` | reasoning | [Checkpoint or SDK reference](https://docs.mistral.ai/models) | `mistralai/Mistral-Small-4-119B-2603` | Yes | 50/50 | — |
| `mistralai/Voxtral-4B-TTS-2603` | speech_synthesis | Published tokenizer | `mistralai/Voxtral-4B-TTS-2603` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `voxtral-mini-transcribe-3` | speech_recognition | [Estimate from documented model family](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) | `mistralai/Ministral-3-3B-Instruct-2512` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `voxtral-mini-transcribe-3-0` | speech_recognition | [Estimate from documented model family](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) | `mistralai/Ministral-3-3B-Instruct-2512` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `voxtral-mini-transcribe-latest` | speech_recognition | [Estimate from documented model family](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) | `mistralai/Ministral-3-3B-Instruct-2512` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `voxtral-mini-tts-2603` | speech_synthesis | Checkpoint or SDK reference | `mistralai/Voxtral-4B-TTS-2603` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `voxtral-small-2507` | generation | [Checkpoint or SDK reference](https://huggingface.co/mistralai/Voxtral-Small-24B-2507/tree/da5b42409f279fdd92febee0511a6c32828569c1) | `mistralai/Voxtral-Small-24B-2507` | Yes | 50/50 | — |
| `voxtral-small-latest` | generation | [Checkpoint or SDK reference](https://docs.mistral.ai/models) | `mistralai/Voxtral-Small-24B-2507` | Yes | 50/50 | — |
| `voxtral-small-transcribe-3` | speech_recognition | [Estimate from documented model family](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) | `mistralai/Mistral-Small-4-119B-2603` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `voxtral-small-transcribe-3-0` | speech_recognition | [Estimate from documented model family](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) | `mistralai/Mistral-Small-4-119B-2603` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `voxtral-small-transcribe-latest` | speech_recognition | [Estimate from documented model family](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) | `mistralai/Mistral-Small-4-119B-2603` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## mistralai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `mistralai/Devstral-2-123B-Instruct-2512` | reasoning | Published tokenizer | `mistralai/Devstral-2-123B-Instruct-2512` | — | — | — |
| `mistralai/Devstral-Small-2-24B-Instruct-2512` | reasoning | Published tokenizer | `mistralai/Devstral-Small-2-24B-Instruct-2512` | — | — | — |
| `mistralai/Magistral-Small-2509` | generation | Published tokenizer | `mistralai/Magistral-Small-2509` | — | — | — |
| `mistralai/Ministral-3-14B-Instruct-2512` | generation | Published tokenizer | `mistralai/Ministral-3-14B-Instruct-2512` | — | — | — |
| `mistralai/Ministral-3-14B-Reasoning-2512` | reasoning | Published tokenizer | `mistralai/Ministral-3-14B-Reasoning-2512` | — | — | — |
| `mistralai/Ministral-3-3B-Instruct-2512` | generation | Published tokenizer | `mistralai/Ministral-3-3B-Instruct-2512` | — | — | — |
| `mistralai/Ministral-3-3B-Reasoning-2512` | reasoning | Published tokenizer | `mistralai/Ministral-3-3B-Reasoning-2512` | — | — | — |
| `mistralai/Ministral-3-8B-Instruct-2512` | generation | Published tokenizer | `mistralai/Ministral-3-8B-Instruct-2512` | — | — | — |
| `mistralai/Ministral-3-8B-Reasoning-2512` | reasoning | Published tokenizer | `mistralai/Ministral-3-8B-Reasoning-2512` | — | — | — |
| `mistralai/Mistral-7B-Instruct-v0.3` | generation | Published tokenizer | `mistralai/Mistral-7B-Instruct-v0.3` | — | — | — |
| `mistralai/Mistral-Large-3-675B-Instruct-2512` | generation | Published tokenizer | `mistralai/Mistral-Large-3-675B-Instruct-2512` | — | — | — |
| `mistralai/Mistral-Large-4-1T-A52B` | generation | Published tokenizer | `mistralai/Mistral-Large-4-1T-A52B` | — | — | — |
| `mistralai/Mistral-Medium-3.5-128B` | generation | Published tokenizer | `mistralai/Mistral-Medium-3.5-128B` | — | — | — |
| `mistralai/Mistral-Multimodal-Embed-1B` | embedding | Published tokenizer | `mistralai/Mistral-Multimodal-Embed-1B` | — | — | — |
| `mistralai/Mistral-Nemo-Instruct-2407` | generation | Published tokenizer | `mistralai/Mistral-Nemo-Instruct-2407` | — | — | — |
| `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | generation | Published tokenizer | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | — | — | — |
| `mistralai/Mistral-Small-4-119B-2603` | generation | Published tokenizer | `mistralai/Mistral-Small-4-119B-2603` | — | — | — |
| `mistralai/Mixtral-8x7B-Instruct-v0.1` | generation | Published tokenizer | `mistralai/Mixtral-8x7B-Instruct-v0.1` | — | — | — |
| `mistralai/Shieldstral-1.0-3B` | generation | Published tokenizer | `mistralai/Shieldstral-1.0-3B` | — | — | — |
| `mistralai/Voxtral-Small-24B-2507` | generation | Published tokenizer | `mistralai/Voxtral-Small-24B-2507` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## mixedbread-ai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `mixedbread-ai/mxbai-embed-large-v1` | embedding | Published tokenizer | `mixedbread-ai/mxbai-embed-large-v1` | — | — | — |

## MongoDB

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `MongoDB/voyage-4-nano` | embedding | Published tokenizer | `MongoDB/voyage-4-nano` | — | — | — |
| `rerank-2.5` | reranking | Published tokenizer | `MongoDB/rerank-2.5` | — | — | — |
| `rerank-2.5-lite` | reranking | Published tokenizer | `MongoDB/rerank-2.5-lite` | — | — | — |
| `rerank-3` | reranking | Published tokenizer | `MongoDB/rerank-3` | — | — | — |
| `rerank-3-lite` | reranking | Published tokenizer | `MongoDB/rerank-3-lite` | — | — | — |

## moonshotai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `kimi-k2.6` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/moonshotai/Kimi-K2.6/tree/7eb5002f6aadc958aed6a9177b7ed26bb94011bb) | `moonshotai/Kimi-K2.6` | Yes | 50/50 | 50/50 |
| `kimi-k2.7-code` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/moonshotai/Kimi-K2.7-Code/tree/74797c9c62378b951a1f6fcf5c4631024e9b8bef) | `moonshotai/Kimi-K2.7-Code` | Yes | 50/50 | 50/50 |
| `kimi-k2.7-code-highspeed` | reasoning | [Checkpoint or SDK reference](https://platform.kimi.ai/) | `moonshotai/Kimi-K2.7-Code` | Yes | 50/50 | — |
| `kimi-k3` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/moonshotai/Kimi-K3/tree/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b) | `moonshotai/Kimi-K3` | Yes | 50/50 | 50/50 |
| `kimi-k3.1-pro` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/tree/80aff651e9b2d2f5b9f70f92a0a7a77054418e16) | `moonshotai/Kimi-K3.1-Pro` | Yes | [50/50 SDK](evidence/renderer-text-results.json) | — |
| `kimi-k3.1-pro-highspeed` | reasoning | [Checkpoint or SDK reference](https://platform.kimi.ai/) | `moonshotai/Kimi-K3.1-Pro` | Yes | 50/50 | — |
| `moonshotai/Kimi-K2.6` | generation | Published tokenizer | `moonshotai/Kimi-K2.6` | — | — | — |
| `moonshotai/Kimi-K2.7-Code` | generation | Published tokenizer | `moonshotai/Kimi-K2.7-Code` | — | — | — |
| `moonshotai/Kimi-K3` | generation | Published tokenizer | `moonshotai/Kimi-K3` | — | — | — |
| `moonshotai/Kimi-K3.1-Pro` | generation | Published tokenizer | `moonshotai/Kimi-K3.1-Pro` | — | — | — |

## Motif-Technologies

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `Motif-Technologies/Motif-2-12.7B-Instruct` | generation | Published tokenizer | `Motif-Technologies/Motif-2-12.7B-Instruct` | — | — | — |
| `Motif-Technologies/Motif-2-12.7B-Reasoning` | reasoning | Published tokenizer | `Motif-Technologies/Motif-2-12.7B-Reasoning` | — | — | — |
| `Motif-Technologies/Motif-3` | generation | Published tokenizer | `Motif-Technologies/Motif-3` | — | — | — |

## Nanbeige

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `Nanbeige/Nanbeige4.3-33B` | generation | Published tokenizer | `Nanbeige/Nanbeige4.3-33B` | — | — | — |
| `Nanbeige/Nanbeige4.3-3B` | generation | Published tokenizer | `Nanbeige/Nanbeige4.3-3B` | — | — | — |

## naver-hyperclovax

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B` | generation | Published tokenizer | `naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B` | — | — | — |
| `naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B` | generation | Published tokenizer | `naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B` | — | — | — |
| `naver-hyperclovax/HyperCLOVAX-SEED-Think-14B` | generation | Published tokenizer | `naver-hyperclovax/HyperCLOVAX-SEED-Think-14B` | — | — | — |
| `naver-hyperclovax/HyperCLOVAX-SEED-Think-32B` | generation | Published tokenizer | `naver-hyperclovax/HyperCLOVAX-SEED-Think-32B` | — | — | — |

## nex-agi

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `nex-agi/Nex-N3-266B-Base` | generation | Published tokenizer | `nex-agi/Nex-N3-266B-Base` | — | — | — |

## NGA-KR

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `NGA-KR/ko-embed-midm` | embedding | Published tokenizer | `NGA-KR/ko-embed-midm` | — | — | — |

## nlpai-lab

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `nlpai-lab/KURE-Reranker-base` | reranking | Published tokenizer | `nlpai-lab/KURE-Reranker-base` | — | — | — |
| `nlpai-lab/KURE-Reranker-nano` | reranking | Published tokenizer | `nlpai-lab/KURE-Reranker-nano` | — | — | — |
| `nlpai-lab/KURE-Sparse-base` | embedding | Published tokenizer | `nlpai-lab/KURE-Sparse-base` | — | — | — |
| `nlpai-lab/KURE-Sparse-nano` | embedding | Published tokenizer | `nlpai-lab/KURE-Sparse-nano` | — | — | — |
| `nlpai-lab/KURE-v1` | embedding | Published tokenizer | `nlpai-lab/KURE-v1` | — | — | — |
| `nlpai-lab/KURE-v2` | embedding | Published tokenizer | `nlpai-lab/KURE-v2` | — | — | — |
| `nlpai-lab/KURE-v3` | embedding | Published tokenizer | `nlpai-lab/KURE-v3` | — | — | — |
| `nlpai-lab/KoE5` | embedding | Published tokenizer | `nlpai-lab/KoE5` | — | — | — |

## nomic-ai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `nomic-ai/nomic-embed-text-v1` | embedding | Published tokenizer | `nomic-ai/nomic-embed-text-v1` | — | — | — |
| `nomic-ai/nomic-embed-text-v1.5` | embedding | Published tokenizer | `nomic-ai/nomic-embed-text-v1.5` | — | — | — |
| `nomic-ai/nomic-embed-text-v2-moe` | embedding | Published tokenizer | `nomic-ai/nomic-embed-text-v2-moe` | — | — | — |

## nvidia

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `nvidia/Cosmos-Reason1-7B` | reasoning | Published tokenizer | `nvidia/Cosmos-Reason1-7B` | — | — | — |
| `nvidia/Cosmos-Reason2-32B` | reasoning | Published tokenizer | `nvidia/Cosmos-Reason2-32B` | — | — | — |
| `nvidia/Llama-3.1-Nemotron-70B-Instruct-HF` | generation | Published tokenizer | `nvidia/Llama-3.1-Nemotron-70B-Instruct-HF` | — | — | — |
| `nvidia/Llama-3.1-Nemotron-Nano-8B-v1` | reasoning | Published tokenizer | `nvidia/Llama-3.1-Nemotron-Nano-8B-v1` | — | — | — |
| `nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1` | generation | Published tokenizer | `nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1` | — | — | — |
| `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3` | decision | Published tokenizer | `nvidia/Llama-3.1-Nemotron-Safety-Guard-8B-v3` | — | — | — |
| `nvidia/Llama-3_1-Nemotron-Ultra-253B-v1` | reasoning | Published tokenizer | `nvidia/Llama-3_1-Nemotron-Ultra-253B-v1` | — | — | — |
| `nvidia/Llama-3_3-Nemotron-Super-49B-v1` | reasoning | Published tokenizer | `nvidia/Llama-3_3-Nemotron-Super-49B-v1` | — | — | — |
| `nvidia/Llama3-ChatQA-1.5-8B` | generation | Published tokenizer | `nvidia/Llama3-ChatQA-1.5-8B` | — | — | — |
| `nvidia/NV-Embed-v2` | embedding | Published tokenizer | `nvidia/NV-Embed-v2` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-GenRM` | decision | Published tokenizer | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-GenRM` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | — | — | — |
| `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` | speech_recognition | Published tokenizer | `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16` | generation | Published tokenizer | `nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-BF16` | — | — | — |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | reasoning | Published tokenizer | `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | — | — | — |
| `nvidia/NVIDIA-Nemotron-Parse-2.0` | image_to_text | Published tokenizer | `nvidia/NVIDIA-Nemotron-Parse-2.0` | — | — | — |
| `nvidia/Nemotron-3-Embed-1B-BF16` | embedding | Published tokenizer | `nvidia/Nemotron-3-Embed-1B-BF16` | — | — | — |
| `nvidia/Nemotron-3-Embed-8B-BF16` | embedding | Published tokenizer | `nvidia/Nemotron-3-Embed-8B-BF16` | — | — | — |
| `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | reasoning | Published tokenizer | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | — | — | — |
| `nvidia/Nemotron-3.5-Embed-1B-BF16` | embedding | Published tokenizer | `nvidia/Nemotron-3.5-Embed-1B-BF16` | — | — | — |
| `nvidia/Nemotron-3.5-Embed-8B-BF16` | embedding | Published tokenizer | `nvidia/Nemotron-3.5-Embed-8B-BF16` | — | — | — |
| `nvidia/Nemotron-3.5-Parse` | image_to_text | Published tokenizer | `nvidia/Nemotron-3.5-Parse` | — | — | — |
| `nvidia/Nemotron-3.5-Rerank-1B-BF16` | reranking | Published tokenizer | `nvidia/Nemotron-3.5-Rerank-1B-BF16` | — | — | — |
| `nvidia/Nemotron-3.5-Rerank-8B-BF16` | reranking | Published tokenizer | `nvidia/Nemotron-3.5-Rerank-8B-BF16` | — | — | — |
| `nvidia/Nemotron-Cascade-2-30B-A3B` | reasoning | Published tokenizer | `nvidia/Nemotron-Cascade-2-30B-A3B` | — | — | — |
| `nvidia/Nemotron-Content-Safety-Reasoning-4B` | reasoning | Published tokenizer | `nvidia/Nemotron-Content-Safety-Reasoning-4B` | — | — | — |
| `nvidia/Nemotron-H-56B-Base-8K` | generation | Published tokenizer | `nvidia/Nemotron-H-56B-Base-8K` | — | — | — |
| `nvidia/Nemotron-H-8B-Base-8K` | generation | Published tokenizer | `nvidia/Nemotron-H-8B-Base-8K` | — | — | — |
| `nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B` | reranking | Published tokenizer | `nvidia/Nemotron-Labs-Agent-Context-Aware-Rerank-4B` | — | — | — |
| `nvidia/Nemotron-Labs-Diffusion-3B` | generation | Published tokenizer | `nvidia/Nemotron-Labs-Diffusion-3B` | — | — | — |
| `nvidia/Nemotron-Labs-Diffusion-8B` | generation | Published tokenizer | `nvidia/Nemotron-Labs-Diffusion-8B` | — | — | — |
| `nvidia/Nemotron-Labs-Sigma-3B` | generation | Published tokenizer | `nvidia/Nemotron-Labs-Sigma-3B` | — | — | — |
| `nvidia/Nemotron-Labs-Sigma-3B-instruct` | generation | Published tokenizer | `nvidia/Nemotron-Labs-Sigma-3B-instruct` | — | — | — |
| `nvidia/Nemotron-Labs-Sigma-8B` | generation | Published tokenizer | `nvidia/Nemotron-Labs-Sigma-8B` | — | — | — |
| `nvidia/Nemotron-Labs-Sigma-8B-instruct` | generation | Published tokenizer | `nvidia/Nemotron-Labs-Sigma-8B-instruct` | — | — | — |
| `nvidia/Nemotron-Mini-4B-Instruct` | generation | Published tokenizer | `nvidia/Nemotron-Mini-4B-Instruct` | — | — | — |
| `nvidia/Nemotron-Orchestrator-8B` | reasoning | Published tokenizer | `nvidia/Nemotron-Orchestrator-8B` | — | — | — |
| `nvidia/audio-flamingo-3-hf` | generation | Published tokenizer | `nvidia/audio-flamingo-3-hf` | — | — | — |
| `nvidia/audio-flamingo-next-hf` | generation | Published tokenizer | `nvidia/audio-flamingo-next-hf` | — | — | — |
| `nvidia/canary-1b-v2` | speech_recognition | Published tokenizer | `nvidia/canary-1b-v2` | — | — | — |
| `nvidia/canary-qwen-2.5b` | speech_recognition | Published tokenizer | `nvidia/canary-qwen-2.5b` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `nvidia/llama-embed-nemotron-8b` | embedding | Published tokenizer | `nvidia/llama-embed-nemotron-8b` | — | — | — |
| `nvidia/llama-nemotron-embed-1b-v2` | embedding | Published tokenizer | `nvidia/llama-nemotron-embed-1b-v2` | — | — | — |
| `nvidia/llama-nemotron-rerank-1b-v2` | reranking | Published tokenizer | `nvidia/llama-nemotron-rerank-1b-v2` | — | — | — |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16/tree/e5e9932441de940c9a62185c870ea5bcd4cd24e2) | `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | Yes | 50/50 | — |
| `nvidia/nemotron-3-ultra-550b-a55b` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/tree/77df655d5e9f8362164ed14dd8b48f8bce657498) | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | Yes | [50/50 SDK](evidence/renderer-text-results.json) | 50/50 |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | speech_recognition | Published tokenizer | `nvidia/nemotron-3.5-asr-streaming-0.6b` | — | — | — |
| `nvidia/nemotron-3.5-bolt-e4b` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/tree/45cdd367821cb229f1484dfa665954f738f710dc) | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` | Yes | 50/50 | — |
| `nvidia/nemotron-3.5-content-safety` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/nvidia/Nemotron-3.5-Content-Safety/tree/35645ed3543b7e7ffaed2e788699e57a5051497c) | `nvidia/Nemotron-3.5-Content-Safety` | Yes | 50/50 | 28/50 raw · [50/50 framed](studies/prompt-templates.md) |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | Yes | 50/50 | — |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/tree/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe) | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | Yes | [50/50 SDK](evidence/renderer-text-results.json) | — |
| `nvidia/nemotron-speech-streaming-en-0.6b` | speech_recognition | Published tokenizer | `nvidia/nemotron-speech-streaming-en-0.6b` | — | — | — |
| `nvidia/parakeet-tdt-0.6b-v2` | speech_recognition | Published tokenizer | `nvidia/parakeet-tdt-0.6b-v2` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `nvidia/parakeet-tdt-0.6b-v3` | speech_recognition | Published tokenizer | `nvidia/parakeet-tdt-0.6b-v3` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## openai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `gpt-3.5-turbo` | generation | Bundled cl100k_base | — | — | — | — |
| `gpt-4` | generation | Bundled cl100k_base | — | — | — | — |
| `gpt-4.1` | generation | Bundled o200k_base | — | — | — | — |
| `gpt-4.1-mini` | generation | Bundled o200k_base | — | — | — | — |
| `gpt-4o` | generation | Bundled o200k_base | — | — | — | — |
| `gpt-4o-2024-08-06` | generation | Bundled o200k_base | — | — | — | — |
| `gpt-4o-2024-11-20` | generation | Bundled o200k_base | — | — | — | — |
| `gpt-4o-mini` | generation | Bundled o200k_base | — | — | — | — |
| `gpt-4o-mini-tts` | speech_synthesis | Bundled o200k_base | — | — | — | — |
| `gpt-5` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5-mini` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5-nano` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5-pro` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.1` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.1-codex` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.1-codex-max` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.2` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.2-codex` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.2-pro` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.3-codex` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.4` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.4-mini` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.4-nano` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.4-pro` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.5` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.5-pro` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.6` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.6-luna` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.6-sol` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-5.6-terra` | reasoning | Bundled o200k_base | — | — | — | — |
| `gpt-6-astra` | reasoning | [Measured o200k_base estimate](https://github.com/williamliu-ai/token-count-compare/blob/c66f57da4ba4f9980d3002a30a448fa6fac8e143/results/verification-counts-only-2026-10-12.json) | — | Yes | — | 50/50 |
| `gpt-6-astra-healthcare` | reasoning | [Configured from gpt-6-astra](https://help.openai.com/en/articles/20001656-healthcare-model-configurations-in-the-openai-api) | — | Yes | — | — |
| `gpt-6-luna` | reasoning | [Measured o200k_base estimate](https://github.com/williamliu-ai/token-count-compare/blob/c66f57da4ba4f9980d3002a30a448fa6fac8e143/results/verification-counts-only-2026-10-12.json) | — | Yes | — | 50/50 |
| `gpt-6-luna-healthcare` | reasoning | [Configured from gpt-6-luna](https://help.openai.com/en/articles/20001656-healthcare-model-configurations-in-the-openai-api) | — | — | — | — |
| `gpt-6-sol` | reasoning | [Measured o200k_base estimate](https://github.com/williamliu-ai/token-count-compare/blob/c66f57da4ba4f9980d3002a30a448fa6fac8e143/results/verification-counts-only-2026-10-12.json) | — | Yes | — | 50/50 |
| `gpt-6.1-sol` | reasoning | [Measured o200k_base estimate](https://github.com/jeonghoon-ad/learning-to-read-events/tree/88c799958057a4af1fbc401929c1c07bd6a2b980/s5_room_swap/results/openai) | — | Yes | — | 49/49 |
| `gpt-6.1-sol-healthcare` | reasoning | [Configured from gpt-6.1-sol](https://help.openai.com/en/articles/20001656-healthcare-model-configurations-in-the-openai-api) | — | Yes | — | — |
| `gpt-6.1-terra` | reasoning | [Measured o200k_base estimate](https://github.com/jeonghoon-ad/learning-to-read-events/tree/88c799958057a4af1fbc401929c1c07bd6a2b980/s5_room_swap/results/openai_gpt-6.1-terra) | — | Yes | — | — |
| `gpt-6.1-terra-healthcare` | reasoning | [Configured from gpt-6.1-terra](https://help.openai.com/en/articles/20001656-healthcare-model-configurations-in-the-openai-api) | — | — | — | — |
| `gpt-6.2-astra` | reasoning | [Measured o200k_base estimate](https://github.com/JohnnyTheTank/triple-action-poker-bench/tree/c70356f131fe0616efb299c9b3de457ffc503c11/runs) | — | Yes | — | — |
| `gpt-6.2-astra-healthcare` | reasoning | [Configured from gpt-6.2-astra](https://help.openai.com/en/articles/20001656-healthcare-model-configurations-in-the-openai-api) | — | Yes | — | — |
| `gpt-6.2-sol` | reasoning | [Measured o200k_base estimate](https://github.com/jeonghoon-ad/learning-to-read-events/tree/88c799958057a4af1fbc401929c1c07bd6a2b980/s5_room_swap/results/openai_gpt-6.2-sol) | — | Yes | — | — |
| `gpt-6.2-sol-healthcare` | reasoning | [Configured from gpt-6.2-sol](https://help.openai.com/en/articles/20001656-healthcare-model-configurations-in-the-openai-api) | — | Yes | — | — |
| `gpt-6.3-astra` | reasoning | [Measured o200k_base estimate](https://github.com/Ikaleio/lm-detector-collections/releases/tag/gpt-6.3-astra-openrouter-openai-low-20261212) | — | — | — | — |
| `gpt-6.3-astra-healthcare` | reasoning | [Configured from gpt-6.3-astra](https://help.openai.com/en/articles/20001656-healthcare-model-configurations-in-the-openai-api) | — | — | — | — |
| `gpt-audio-1.5` | speech_to_speech | Generic estimate | — | — | — | — |
| `gpt-audio-mini` | speech_to_speech | Generic estimate | — | — | — | — |
| `gpt-daybreak-blue-latest` | reasoning | [Configured from gpt-5.6-sol](https://developers.openai.com/api/docs/models/gpt-daybreak-blue-latest) | — | Yes | — | — |
| `gpt-daybreak-red-latest` | reasoning | [Configured from gpt-5.6-cyber](https://developers.openai.com/api/docs/models/gpt-daybreak-red-latest) | — | Yes | — | — |
| `gpt-realtime` | speech_to_speech | Generic estimate | — | — | — | — |
| `gpt-realtime-1.5` | speech_to_speech | Generic estimate | — | — | — | — |
| `gpt-realtime-2` | speech_to_speech | Generic estimate | — | — | — | — |
| `gpt-realtime-2.1` | speech_to_speech | Generic estimate | — | — | — | — |
| `gpt-realtime-2.1-mini` | speech_to_speech | Generic estimate | — | — | — | — |
| `gpt-realtime-mini` | speech_to_speech | Generic estimate | — | — | — | — |
| `o1` | reasoning | Bundled o200k_base | — | — | — | — |
| `o3` | reasoning | Bundled o200k_base | — | — | — | — |
| `o3-pro` | reasoning | Bundled o200k_base | — | — | — | — |
| `o4-mini` | reasoning | Bundled o200k_base | — | — | — | — |
| `openai/gpt-oss-120b` | reasoning | Bundled o200k_base | — | — | — | — |
| `openai/gpt-oss-20b` | reasoning | Bundled o200k_base | — | — | — | — |
| `openai/whisper-large-v2` | speech_recognition | Published tokenizer | `openai/whisper-large-v2` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `openai/whisper-large-v3` | speech_recognition | Published tokenizer | `openai/whisper-large-v3` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `openai/whisper-large-v3-turbo` | speech_recognition | Published tokenizer | `openai/whisper-large-v3-turbo` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `text-embedding-3-large` | embedding | Bundled cl100k_base | — | — | — | — |
| `text-embedding-3-small` | embedding | Bundled cl100k_base | — | — | — | — |
| `text-embedding-ada-002` | embedding | Bundled cl100k_base | — | — | — | — |

## openbmb

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `openbmb/MiniCPM5-15B-A2.5B` | generation | Published tokenizer | `openbmb/MiniCPM5-15B-A2.5B` | — | — | — |
| `openbmb/MiniCPM5-1B` | generation | Published tokenizer | `openbmb/MiniCPM5-1B` | — | — | — |
| `openbmb/MiniCPM5-2B` | generation | Published tokenizer | `openbmb/MiniCPM5-2B` | — | — | — |

## openrouter

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `google/gemini-3.1-flash-lite-preview` | reasoning | [Partially matched family tokenizer](https://yfarmx.com/api/model-compare?a=google%2Fgemini-3.1-flash-lite-preview&b=openai%2Fgpt-4o) | `google/gemma-4-E4B-it` | — | — | — |
| `mistralai/mistral-large-4-0` | reasoning | [Checkpoint or SDK reference](https://github.com/tokenwaster/llm-testing-public/tree/0edab2520244ef34e1572959d0b3c1be335a46a4/runs/2026-10-10_090304) | `mistralai/Mistral-Large-4-1T-A52B` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `moonshotai/kimi-k2.7-code` | generation | [Checkpoint or SDK reference](https://github.com/tokenwaster/llm-testing-public/tree/0edab2520244ef34e1572959d0b3c1be335a46a4/runs) | `moonshotai/Kimi-K2.7-Code` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## opensearch-project

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `opensearch-project/opensearch-neural-embed-v1` | embedding | Published tokenizer | `opensearch-project/opensearch-neural-embed-v1` | — | — | — |

## particle-ai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `particle-1` | reasoning | [Estimate from documented model family](https://particle.ai/blog/introducing-particle-1) | `deepseek-ai/DeepSeek-V4.1-Flash` | — | — | — |
| `particle-ai/particle-1` | reasoning | [Estimate from documented model family](https://particle.ai/blog/introducing-particle-1) | `deepseek-ai/DeepSeek-V4.1-Flash` | — | — | — |

## perplexity

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `sonar` | generation | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=perplexity%2Fsonar&b=meta-llama%2Fllama-3.3-70b-instruct) | `meta-llama/Llama-3.3-70B-Instruct` | Yes | — | 48/50 |
| `sonar-deep-research` | reasoning | [Partially matched family tokenizer](https://community.perplexity.ai/t/468/1) | `deepseek-ai/DeepSeek-R1` | Yes | — | — |
| `sonar-pro` | generation | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=perplexity%2Fsonar-pro&b=meta-llama%2Fllama-3.3-70b-instruct) | `meta-llama/Llama-3.3-70B-Instruct` | Yes | — | 48/50 |
| `sonar-reasoning-pro` | reasoning | [Partially matched family tokenizer](https://github.com/crmne/ruby_llm/tree/883e366ef5ba606d29bc3fe087ed848b69be602c/spec/fixtures/vcr_cassettes) | `meta-llama/Llama-3.3-70B-Instruct` | Yes | — | — |

## perplexity-ai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `perplexity-ai/pplx-embed-v1-0.6b` | embedding | Published tokenizer | `perplexity-ai/pplx-embed-v1-0.6b` | — | — | — |
| `perplexity-ai/pplx-embed-v1-4b` | embedding | Published tokenizer | `perplexity-ai/pplx-embed-v1-4b` | — | — | — |
| `perplexity-ai/pplx-embed-v2-context-0.6b` | embedding | Published tokenizer | `perplexity-ai/pplx-embed-v2-context-0.6b` | — | — | — |
| `perplexity-ai/pplx-embed-v2-context-9b` | embedding | Published tokenizer | `perplexity-ai/pplx-embed-v2-context-9b` | — | — | — |
| `perplexity-ai/pplx-embed-v2-late-0.6b` | embedding | Published tokenizer | `perplexity-ai/pplx-embed-v2-late-0.6b` | — | — | — |
| `perplexity-ai/pplx-embed-v2-late-9b` | embedding | Published tokenizer | `perplexity-ai/pplx-embed-v2-late-9b` | — | — | — |

## Qwen

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `Qwen/QwQ-32B` | generation | Published tokenizer | `Qwen/QwQ-32B` | — | — | — |
| `Qwen/Qwen2.5-14B-Instruct` | generation | Published tokenizer | `Qwen/Qwen2.5-14B-Instruct` | — | — | — |
| `Qwen/Qwen2.5-72B-Instruct` | generation | Published tokenizer | `Qwen/Qwen2.5-72B-Instruct` | — | — | — |
| `Qwen/Qwen2.5-7B-Instruct` | generation | Published tokenizer | `Qwen/Qwen2.5-7B-Instruct` | — | — | — |
| `Qwen/Qwen2.5-Coder-32B-Instruct` | generation | Published tokenizer | `Qwen/Qwen2.5-Coder-32B-Instruct` | — | — | — |
| `Qwen/Qwen3-0.6B` | generation | Published tokenizer | `Qwen/Qwen3-0.6B` | — | — | — |
| `Qwen/Qwen3-1.7B` | generation | Published tokenizer | `Qwen/Qwen3-1.7B` | — | — | — |
| `Qwen/Qwen3-14B` | generation | Published tokenizer | `Qwen/Qwen3-14B` | — | — | — |
| `Qwen/Qwen3-235B-A22B` | generation | Published tokenizer | `Qwen/Qwen3-235B-A22B` | — | — | — |
| `Qwen/Qwen3-235B-A22B-Instruct-2507` | generation | Published tokenizer | `Qwen/Qwen3-235B-A22B-Instruct-2507` | — | — | — |
| `Qwen/Qwen3-30B-A3B` | generation | Published tokenizer | `Qwen/Qwen3-30B-A3B` | — | — | — |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | generation | Published tokenizer | `Qwen/Qwen3-30B-A3B-Instruct-2507` | — | — | — |
| `Qwen/Qwen3-32B` | generation | Published tokenizer | `Qwen/Qwen3-32B` | — | — | — |
| `Qwen/Qwen3-4B` | generation | Published tokenizer | `Qwen/Qwen3-4B` | — | — | — |
| `Qwen/Qwen3-4B-Instruct-2507` | generation | Published tokenizer | `Qwen/Qwen3-4B-Instruct-2507` | — | — | — |
| `Qwen/Qwen3-4B-Thinking-2507` | reasoning | Published tokenizer | `Qwen/Qwen3-4B-Thinking-2507` | — | — | — |
| `Qwen/Qwen3-8B` | generation | Published tokenizer | `Qwen/Qwen3-8B` | — | — | — |
| `Qwen/Qwen3-ASR-0.6B-hf` | speech_recognition | Published tokenizer | `Qwen/Qwen3-ASR-0.6B-hf` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `Qwen/Qwen3-ASR-1.7B-hf` | speech_recognition | Published tokenizer | `Qwen/Qwen3-ASR-1.7B-hf` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` | generation | Published tokenizer | `Qwen/Qwen3-Coder-30B-A3B-Instruct` | — | — | — |
| `Qwen/Qwen3-Coder-480B-A35B-Instruct` | generation | Published tokenizer | `Qwen/Qwen3-Coder-480B-A35B-Instruct` | — | — | — |
| `Qwen/Qwen3-Coder-Next` | generation | Published tokenizer | `Qwen/Qwen3-Coder-Next` | — | — | — |
| `Qwen/Qwen3-Embedding-0.6B` | embedding | Published tokenizer | `Qwen/Qwen3-Embedding-0.6B` | — | — | — |
| `Qwen/Qwen3-Embedding-4B` | embedding | Published tokenizer | `Qwen/Qwen3-Embedding-4B` | — | — | — |
| `Qwen/Qwen3-Embedding-8B` | embedding | Published tokenizer | `Qwen/Qwen3-Embedding-8B` | — | — | — |
| `Qwen/Qwen3-Next-80B-A3B-Instruct` | generation | Published tokenizer | `Qwen/Qwen3-Next-80B-A3B-Instruct` | — | — | — |
| `Qwen/Qwen3-Reranker-0.6B` | reranking | Published tokenizer | `Qwen/Qwen3-Reranker-0.6B` | — | — | — |
| `Qwen/Qwen3-Reranker-4B` | reranking | Published tokenizer | `Qwen/Qwen3-Reranker-4B` | — | — | — |
| `Qwen/Qwen3-Reranker-8B` | reranking | Published tokenizer | `Qwen/Qwen3-Reranker-8B` | — | — | — |
| `Qwen/Qwen3-VL-235B-A22B-Instruct` | generation | Published tokenizer | `Qwen/Qwen3-VL-235B-A22B-Instruct` | — | — | — |
| `Qwen/Qwen3-VL-30B-A3B-Instruct` | generation | Published tokenizer | `Qwen/Qwen3-VL-30B-A3B-Instruct` | — | — | — |
| `Qwen/Qwen3-VL-8B-Instruct` | generation | Published tokenizer | `Qwen/Qwen3-VL-8B-Instruct` | — | — | — |
| `Qwen/Qwen3-VL-Embedding-2B` | embedding | Published tokenizer | `Qwen/Qwen3-VL-Embedding-2B` | — | — | — |
| `Qwen/Qwen3-VL-Embedding-8B` | embedding | Published tokenizer | `Qwen/Qwen3-VL-Embedding-8B` | — | — | — |
| `Qwen/Qwen3.5-0.8B` | generation | Published tokenizer | `Qwen/Qwen3.5-0.8B` | — | — | — |
| `Qwen/Qwen3.5-27B` | generation | Published tokenizer | `Qwen/Qwen3.5-27B` | — | — | — |
| `Qwen/Qwen3.5-2B` | generation | Published tokenizer | `Qwen/Qwen3.5-2B` | — | — | — |
| `Qwen/Qwen3.5-35B-A3B` | generation | Published tokenizer | `Qwen/Qwen3.5-35B-A3B` | — | — | — |
| `Qwen/Qwen3.5-397B-A17B` | generation | Published tokenizer | `Qwen/Qwen3.5-397B-A17B` | — | — | — |
| `Qwen/Qwen3.5-4B` | generation | Published tokenizer | `Qwen/Qwen3.5-4B` | — | — | — |
| `Qwen/Qwen3.5-9B` | generation | Published tokenizer | `Qwen/Qwen3.5-9B` | — | — | — |
| `Qwen/Qwen3.6-27B` | generation | Published tokenizer | `Qwen/Qwen3.6-27B` | — | — | — |
| `Qwen/Qwen3.8-2.4T-A95B` | reasoning | Published tokenizer | `Qwen/Qwen3.8-2.4T-A95B` | — | — | — |
| `Qwen/Qwen3.8-27B` | reasoning | Published tokenizer | `Qwen/Qwen3.8-27B` | — | — | — |
| `Qwen/Qwen3.8-Flash-Next` | reasoning | Published tokenizer | `Qwen/Qwen3.8-Flash-Next` | — | — | — |
| `Qwen/Qwen3Guard-Gen-0.6B` | decision | Published tokenizer | `Qwen/Qwen3Guard-Gen-0.6B` | — | — | — |
| `Qwen/Qwen4-35B-A3B` | reasoning | Published tokenizer | `Qwen/Qwen4-35B-A3B` | — | — | — |

## RadixArk

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `RadixArk/DaisyRose-27B` | reasoning | Published tokenizer | `RadixArk/DaisyRose-27B` | — | — | — |

## RecursiveSI

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `RecursiveSI/flint-v1.1` | reasoning | Published tokenizer | `RecursiveSI/flint-v1.1` | — | — | — |

## reflection

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `reflection/Beam-1.0-501B-A23B` | reasoning | Published tokenizer | `reflection/Beam-1.0-501B-A23B` | — | — | — |

## ricursiveAI

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `ricursiveAI/Ripple-65B-Preview` | reasoning | Published tokenizer | `ricursiveAI/Ripple-65B-Preview` | — | — | — |

## salesforce-sovereign-intelligence

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `salesforce-sovereign-intelligence/SOV-Transcribe-1` | speech_recognition | Published tokenizer | `salesforce-sovereign-intelligence/SOV-Transcribe-1` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## sarvamai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `sarvamai/sarvam-105b` | reasoning | Published tokenizer | `sarvamai/sarvam-105b` | — | — | — |
| `sarvamai/sarvam-105b-1711-bf16` | reasoning | Published tokenizer | `sarvamai/sarvam-105b-1711-bf16` | — | — | — |
| `sarvamai/sarvam-30b` | reasoning | Published tokenizer | `sarvamai/sarvam-30b` | — | — | — |

## sentence-transformers

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `sentence-transformers/all-MiniLM-L12-v2` | embedding | Published tokenizer | `sentence-transformers/all-MiniLM-L12-v2` | — | — | — |
| `sentence-transformers/all-MiniLM-L6-v2` | embedding | Published tokenizer | `sentence-transformers/all-MiniLM-L6-v2` | — | — | — |
| `sentence-transformers/all-mpnet-base-v2` | embedding | Published tokenizer | `sentence-transformers/all-mpnet-base-v2` | — | — | — |
| `sentence-transformers/multi-qa-mpnet-base-dot-v1` | embedding | Published tokenizer | `sentence-transformers/multi-qa-mpnet-base-dot-v1` | — | — | — |
| `sentence-transformers/paraphrase-MiniLM-L6-v2` | embedding | Published tokenizer | `sentence-transformers/paraphrase-MiniLM-L6-v2` | — | — | — |
| `sentence-transformers/paraphrase-mpnet-base-v2` | embedding | Published tokenizer | `sentence-transformers/paraphrase-mpnet-base-v2` | — | — | — |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | embedding | Published tokenizer | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | — | — | — |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | embedding | Published tokenizer | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | — | — | — |

## skt

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `skt/A.X-4.0` | generation | Published tokenizer | `skt/A.X-4.0` | — | — | — |
| `skt/A.X-4.0-Light` | generation | Published tokenizer | `skt/A.X-4.0-Light` | — | — | — |
| `skt/A.X-K1` | generation | Published tokenizer | `skt/A.X-K1` | — | — | — |
| `skt/A.X-K2` | generation | Published tokenizer | `skt/A.X-K2` | — | — | — |

## Snowflake

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | embedding | Published tokenizer | `Snowflake/snowflake-arctic-embed-l-v2.0` | — | — | — |

## stepfun

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `stepaudio-3-gen-preview` | audio_generation | Generic estimate | — | — | — | — |
| `stepfun/step-5` | reasoning | [Partially matched family tokenizer](https://github.com/Ikaleio/lm-detector-collections/releases/tag/archive-2026-12-05) | `stepfun-ai/Step-5-Preview` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## stepfun-ai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `stepfun-ai/Step-5-Preview` | reasoning | Published tokenizer | `stepfun-ai/Step-5-Preview` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## swiss-ai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `swiss-ai/Apertus-70B-Instruct-2509` | generation | Published tokenizer | `swiss-ai/Apertus-70B-Instruct-2509` | — | — | — |
| `swiss-ai/Apertus-8B-Instruct-2509` | generation | Published tokenizer | `swiss-ai/Apertus-8B-Instruct-2509` | — | — | — |

## tencent

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `tencent/Hy4` | reasoning | Published tokenizer | `tencent/Hy4` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `tencent/Hy4-flash` | reasoning | Published tokenizer | `tencent/Hy4-flash` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## thenlper

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `thenlper/gte-base` | embedding | Published tokenizer | `thenlper/gte-base` | — | — | — |
| `thenlper/gte-large` | embedding | Published tokenizer | `thenlper/gte-large` | — | — | — |
| `thenlper/gte-small` | embedding | Published tokenizer | `thenlper/gte-small` | — | — | — |

## thinkingmachines

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `thinkingmachines/Inkling` | reasoning | Published tokenizer | `thinkingmachines/Inkling` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `thinkingmachines/Inkling-2-Mini` | reasoning | Published tokenizer | `thinkingmachines/Inkling-2-Mini` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `thinkingmachines/Inkling-2-Small` | reasoning | Published tokenizer | `thinkingmachines/Inkling-2-Small` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `thinkingmachines/Inkling-Small` | reasoning | Published tokenizer | `thinkingmachines/Inkling-Small` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |

## tinker

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `tinker/thinkingmachines/Inkling` | reasoning | Bundled o200k_base | — | — | [50/50](studies/inkling.md) | — |
| `tinker/thinkingmachines/Inkling-2-Mini` | reasoning | Published tokenizer | `thinkingmachines/h200k_base_chat` | — | [50/50](studies/inkling.md) | — |
| `tinker/thinkingmachines/Inkling-2-Small` | reasoning | Published tokenizer | `thinkingmachines/h200k_base_chat` | — | [50/50](studies/inkling.md) | — |
| `tinker/thinkingmachines/Inkling-Small` | reasoning | Bundled o200k_base | — | — | [50/50](studies/inkling.md) | — |

## tokyotech-llm

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `tokyotech-llm/Qwen3-Swallow-30B-A3B-RL-v0.2` | reasoning | Published tokenizer | `tokyotech-llm/Qwen3-Swallow-30B-A3B-RL-v0.2` | — | — | — |
| `tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2` | reasoning | Published tokenizer | `tokyotech-llm/Qwen3-Swallow-32B-RL-v0.2` | — | — | — |
| `tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2` | reasoning | Published tokenizer | `tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2` | — | — | — |

## trillionlabs

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `trillionlabs/Tri-21B-Think` | reasoning | Published tokenizer | `trillionlabs/Tri-21B-Think` | — | — | — |
| `trillionlabs/TxGravity-30B-A5B-Open` | generation | Published tokenizer | `trillionlabs/TxGravity-30B-A5B-Open` | — | — | — |

## UCSC-VLAA

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `UCSC-VLAA/OpenEmbed-0.8B` | embedding | Published tokenizer | `UCSC-VLAA/OpenEmbed-0.8B` | — | — | — |
| `UCSC-VLAA/OpenEmbed-2B` | embedding | Published tokenizer | `UCSC-VLAA/OpenEmbed-2B` | — | — | — |
| `UCSC-VLAA/OpenEmbed-4B` | embedding | Published tokenizer | `UCSC-VLAA/OpenEmbed-4B` | — | — | — |
| `UCSC-VLAA/OpenEmbed-9B` | embedding | Published tokenizer | `UCSC-VLAA/OpenEmbed-9B` | — | — | — |

## upstage

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `solar-mini-4-5` | reasoning | Published tokenizer | `upstage/solar-mini-4-5-tokenizer` | — | — | — |
| `solar-pro-4` | reasoning | Published tokenizer | `upstage/solar-pro4-tokenizer` | — | — | — |
| `upstage/Solar-Open-100B` | generation | Published tokenizer | `upstage/Solar-Open-100B` | — | — | — |
| `upstage/Solar-Open2-250B` | generation | Published tokenizer | `upstage/Solar-Open2-250B` | — | — | — |

## voyageai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `voyage-3` | embedding | Published tokenizer | `voyageai/voyage-3` | — | — | — |
| `voyage-3-large` | embedding | Published tokenizer | `voyageai/voyage-3-large` | — | — | — |
| `voyage-3.5` | embedding | Published tokenizer | `voyageai/voyage-3.5` | — | — | — |
| `voyage-3.5-lite` | embedding | Published tokenizer | `voyageai/voyage-3.5-lite` | — | — | — |
| `voyage-4` | embedding | Published tokenizer | `voyageai/voyage-4` | — | — | — |
| `voyage-4-large` | embedding | Published tokenizer | `voyageai/voyage-4-large` | — | — | — |
| `voyage-4-lite` | embedding | Published tokenizer | `voyageai/voyage-4-lite` | — | — | — |
| `voyage-code-3` | embedding | Published tokenizer | `voyageai/voyage-code-3` | — | — | — |
| `voyage-code-4` | embedding | Published tokenizer | `voyageai/voyage-code-4` | — | — | — |
| `voyage-multimodal-3` | embedding | Published tokenizer | `voyageai/voyage-multimodal-3` | — | — | — |
| `voyage-multimodal-3.5` | embedding | Published tokenizer | `voyageai/voyage-multimodal-3.5` | — | — | — |

## vultr

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `vultr/VultronRetrieverPrime-Qwen3.5-8B-v2` | embedding | Published tokenizer | `vultr/VultronRetrieverPrime-Qwen3.5-8B-v2` | — | — | — |

## xai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `grok-4.20-0309-non-reasoning` | generation | [Partial ASCII word reconstruction using Grok 2 ranks](https://github.com/agentjido/req_llm/tree/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/xai/grok_4_20_0309_non_reasoning) | `xai-org/grok-2` | Yes | — | — |
| `grok-4.20-0309-reasoning` | reasoning | [Partial ASCII word reconstruction using Grok 2 ranks](https://github.com/agentjido/req_llm/tree/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/xai/grok_4_20_0309_reasoning) | `xai-org/grok-2` | Yes | — | — |
| `grok-4.20-multi-agent-0309` | reasoning | [Configured from grok-4.20-0309-reasoning](https://data.x.ai/2026-04-07-grok-4-20-model-card.pdf) | `xai-org/grok-2` | Yes | — | — |
| `grok-4.3` | reasoning | [Partial ASCII word reconstruction using Grok 2 ranks](https://github.com/agentjido/req_llm/tree/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/xai/grok_4_3) | `xai-org/grok-2` | Yes | — | 30/50 |
| `grok-4.5` | reasoning | [Partial emoji and symbol reconstruction with o200k_base](https://yfarmx.com/api/model-compare?a=x-ai%2Fgrok-4.5&b=openai%2Fgpt-4o) | — | Yes | — | 26/50 |
| `grok-4.6` | reasoning | [Partial emoji and symbol reconstruction with o200k_base](https://yfarmx.com/api/model-compare?a=x-ai%2Fgrok-4.6&b=openai%2Fgpt-4o) | — | Yes | — | 26/50 |
| `grok-4.7` | reasoning | [Partial emoji and symbol reconstruction with o200k_base](https://yfarmx.com/api/model-compare?a=x-ai%2Fgrok-4.7&b=openai%2Fgpt-4o) | — | Yes | — | 26/50 |

## xiaomi

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `XiaomiMiMo/MiMo-V2.6-Flash-RL` | reasoning | Published tokenizer | `XiaomiMiMo/MiMo-V2.6-Flash-RL` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `XiaomiMiMo/MiMo-V2.6-Pro-RL` | reasoning | Published tokenizer | `XiaomiMiMo/MiMo-V2.6-Pro-RL` | — | [50/50 checkpoint](evidence/featured-text-results.json) | — |
| `mimo-v2.6-flash` | reasoning | Checkpoint or SDK reference | `XiaomiMiMo/MiMo-V2.6-Flash-RL` | — | [50/50 checkpoint](evidence/featured-text-results.json) | [50/50 hosted](evidence/mimo-results.json) |
| `mimo-v2.6-pro` | reasoning | Checkpoint or SDK reference | `XiaomiMiMo/MiMo-V2.6-Pro-RL` | — | [50/50 checkpoint](evidence/featured-text-results.json) | [50/50 hosted](evidence/mimo-results.json) |
| `mimo-v2.6-pro-ultraspeed` | reasoning | Checkpoint or SDK reference | `XiaomiMiMo/MiMo-V2.6-Pro-RL` | — | [50/50 checkpoint](evidence/featured-text-results.json) | [50/50 hosted](evidence/mimo-results.json) |

## XiaomiMiMo

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | reasoning | Published tokenizer | `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | — | — | — |

## zai

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `glm-4-32b-0414-128k` | generation | [Checkpoint or SDK reference](https://huggingface.co/zai-org/GLM-4-32B-0414/tree/077b5c2f5c43bd3239fd605a0600229e8facbd4a) | `zai-org/GLM-4-32B-0414` | Yes | 50/50 | — |
| `glm-4.5` | reasoning | Published tokenizer | `zai-org/GLM-4.5` | — | — | — |
| `glm-4.5-air` | reasoning | Published tokenizer | `zai-org/GLM-4.5-Air` | — | — | — |
| `glm-4.5-flash` | reasoning | [Partially matched family tokenizer](https://github.com/agentjido/req_llm/tree/d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f/test/support/fixtures/zai/glm_4_5_flash) | `zai-org/GLM-4.5` | Yes | — | — |
| `glm-4.5v` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/zai-org/GLM-4.5V/tree/ed47433b37111465ec527affaaddceff371bca04) | `zai-org/GLM-4.5V` | Yes | 50/50 | 50/50 |
| `glm-4.6` | reasoning | Published tokenizer | `zai-org/GLM-4.6` | — | — | — |
| `glm-4.6v` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/zai-org/GLM-4.6V/tree/4e2d47eb0b41c5280d8294b17cef9e94fdcfff46) | `zai-org/GLM-4.6V` | Yes | 50/50 | 50/50 |
| `glm-4.6v-flash` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/zai-org/GLM-4.6V-Flash/tree/411bb4d77144a3f03accbf4b780f5acb8b7cde4e) | `zai-org/GLM-4.6V-Flash` | Yes | 50/50 | — |
| `glm-4.7` | reasoning | Published tokenizer | `zai-org/GLM-4.7` | — | — | — |
| `glm-4.7-flash` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/zai-org/GLM-4.7-Flash/tree/7dd20894a642a0aa287e9827cb1a1f7f91386b67) | `zai-org/GLM-4.7-Flash` | Yes | 50/50 | 50/50 |
| `glm-4.7-flashx` | reasoning | [Estimate from documented model family](https://vercel.com/ai-gateway/models/glm-4.7-flashx/about) | `zai-org/GLM-4.7-Flash` | Yes | — | — |
| `glm-5` | reasoning | Published tokenizer | `zai-org/GLM-5` | — | — | — |
| `glm-5-turbo` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=z-ai%2Fglm-5-turbo&b=z-ai%2Fglm-5) | `zai-org/GLM-5` | Yes | — | 50/50 |
| `glm-5.1` | reasoning | Published tokenizer | `zai-org/GLM-5.1` | — | — | — |
| `glm-5.2` | reasoning | Published tokenizer | `zai-org/GLM-5.2` | — | — | — |
| `glm-5.3` | reasoning | Published tokenizer | `zai-org/GLM-5.3` | — | — | — |
| `glm-5.3-flash` | reasoning | [Checkpoint or SDK reference](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) | `zai-org/GLM-5.3-Flash` | Yes | [50/50 SDK](evidence/renderer-text-results.json) | 50/50 |
| `glm-5.3-flashx` | reasoning | [Checkpoint or SDK reference](https://docs.z.ai/guides/vlm/glm-5.3-flash) | `zai-org/GLM-5.3-Flash` | Yes | 50/50 | 50/50 |
| `glm-5.3-flashx-legal` | reasoning | [Estimate from documented model family](https://docs.bigmodel.cn/cn/guide/models/vlm/glm-5.3-flash) | `zai-org/GLM-5.3-Flash` | Yes | — | — |
| `glm-5.4` | reasoning | [Inferred family tokenizer](https://huggingface.co/datasets/AJ-Gonzalez/glm-5.4-reasoning-145x/tree/92d72b08352378b68f436a27f1f61a38dbc1850b) | `zai-org/GLM-5.3` | Yes | — | 50/50 |
| `glm-5v-turbo` | reasoning | [Inferred family tokenizer](https://yfarmx.com/api/model-compare?a=z-ai%2Fglm-5v-turbo&b=z-ai%2Fglm-4.5) | `zai-org/GLM-4.5` | Yes | — | 50/50 |

## zai-org

| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |
| --- | --- | --- | --- | --- | ---: | ---: |
| `zai-org/GLM-4.5` | generation | Published tokenizer | `zai-org/GLM-4.5` | — | — | — |
| `zai-org/GLM-4.5-Air` | generation | Published tokenizer | `zai-org/GLM-4.5-Air` | — | — | — |
| `zai-org/GLM-4.6` | generation | Published tokenizer | `zai-org/GLM-4.6` | — | — | — |
| `zai-org/GLM-4.7` | generation | Published tokenizer | `zai-org/GLM-4.7` | — | — | — |
| `zai-org/GLM-5` | generation | Published tokenizer | `zai-org/GLM-5` | — | — | — |
| `zai-org/GLM-5.1` | generation | Published tokenizer | `zai-org/GLM-5.1` | — | — | — |
| `zai-org/GLM-5.2` | generation | Published tokenizer | `zai-org/GLM-5.2` | — | — | — |
| `zai-org/GLM-5.3` | generation | Published tokenizer | `zai-org/GLM-5.3` | — | — | — |
| `zai-org/GLM-5.3-Flash` | generation | Published tokenizer | `zai-org/GLM-5.3-Flash` | — | — | — |
