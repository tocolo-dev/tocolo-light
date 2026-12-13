# Catalog coverage and measurement history

Use the [model inventory](models.md) to check a model’s text method, required tokenizer and available comparisons. The totals count catalog IDs, including named aliases. One tokenizer can serve several deployments. The [machine-readable catalog](../data/models.json) also records media rules and known limits.

## What a text count means

- **Bundled encodings** count ordinary text exactly for `o200k_base` or `cl100k_base`.
- **Published tokenizers** give exact raw counts for the pinned checkpoint when installed. A missing file can trigger a labeled estimate. An invalid installed file produces an error.
- **Estimates** use an SDK reference, a related checkpoint, measured token boundaries or a generic proxy. Agreement with a reference tokenizer alone cannot establish a hosted provider’s preprocessing. [Candidate comparisons for Grok and Sonar](studies/remaining-candidates.md#screening-the-installed-tokenizer-catalog)

Set `Options { exact_text: true, ..Default::default() }` to require exact raw text. Check the request result separately for framing, tool schemas, media and other estimates. The [Korean tokenizer study](studies/korean-tokenizers.md) compares published checkpoints on the same inputs. [한국어 사용 가이드](i18n/korean.md)

## Measurement history

The Rust source crate includes the [studies](studies/) and [measurement summaries](evidence/README.md). The source checkout also contains the replay scripts and input fixtures.

The GPT-OSS [20B](https://developers.openai.com/api/docs/models/gpt-oss-20b) and [120B](https://developers.openai.com/api/docs/models/gpt-oss-120b) profiles use the ordinary o200k ranks. Explicit `AllowAll` recognizes the additional [Harmony control tokens](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py#L115-L147). A chat or Responses count remains an estimate with a `harmony_framing_not_modeled` warning.

Grok 4.20 Multi-Agent inherits the single-agent estimate for visible text. All 152 original generic IDs now have a model-specific method when their assets are installed. Public evidence varies by model. [Model-by-model scores on 137 common prompts](studies/cohort-accuracy.md) · [Grok deployment modes and limits](studies/remaining-candidates.md#grok-420-deployment-modes) · [Original 314 identifiers in 1.1.0](evidence/model-ids-1.1.0.txt)

MiMo V2.6 Flash and Pro support exact raw text counts for the two RL checkpoints and measured estimates for three hosted routes. The checkpoints also support local audio patch counts. [MiMo text and audio measurements](studies/speech-and-frontier.md#xiaomi-mimo-v26) · [Ten-model comparison on the same 20 held-out tasks](studies/openrouter-task-study.md)

For Thinking Machines, use `thinkingmachines/Inkling-2-Small` with Hugging Face checkpoints. Use the Tocolo ID `tinker/thinkingmachines/Inkling-2-Small` for the Tinker SDK's ordinary-text counting rules. The same choice exists for Inkling, Inkling-Small and Inkling-2-Mini. [Tokenizer comparisons and provisioning](studies/inkling.md)

Gemini 4 Argon, Carbon and Hydrogen also support estimates for a single text-only Vertex user message. [Accuracy by route, including Neon](studies/gemini4-and-qwen.md#reconstructed-gemini-4-vocabulary)

[Live validation](live-verification.md) can compare OpenRouter usage or direct provider counts with local estimates. See [the paired preflights](studies/direct-preflights.md) for an example where the generation receipt and the count endpoint assigned different token costs to the same PDF.

A replay of 33 OpenRouter routes compares the change in input tokens when switching between the same prose, code and mixed-text samples. [Shared request results](studies/proxy-coverage.md#shared-openrouter-requests)

Eight additional ordinary-text SDK comparisons and ten single-user template replays are available. [Per-model accuracy and remaining differences](studies/prompt-templates.md)

All four Gemini 4 models returned identical input counts for each of 36 prompts on three OpenRouter providers. The local reconstruction overcounted single-user inputs by one to nine tokens on this workload. [Twelve-route comparison](studies/gemini4-and-qwen.md#the-same-prompts-on-twelve-gemini-routes)

The original 152 generic IDs were evaluated on 137 shared prompts across three suites. The 50-prompt diagnostic suite includes archived hosted measurements for 59 IDs and SDK or checkpoint comparisons for 77 IDs. Together they cover 111 distinct IDs. The evaluation gives per-model counts, the previous baseline, and separate comparisons against archived provider usage. [Sonar Reasoning Pro recordings](studies/sonar-history.md) · [Nova 2 Lite input and reply measurements](studies/nova2-recordings.md) · [Gemini Live and Sonar](studies/live-and-sonar.md) · [Grok word boundaries](studies/grok-words-and-remaining-models.md) · [Evidence for the previous 16 changes](studies/specialist-validation.md) · [Common-prompt results and limits](studies/proxy-coverage.md) · [Diagnostic and embedding results](studies/diagnostic-validation.md) · [Hosted tokenizer comparisons](studies/hosted-validation.md) · [Gemini 4 and Qwen Max comparisons](studies/gemini4-and-qwen.md) · [Recent GPT, MiniMax and Gemini measurements](studies/frontier-validation.md) · [Qwen Character, Qwen Flash and Gemini alias measurements](studies/qwen-character-and-gemini-aliases.md) · [Claude and Gemini reconstruction](studies/reconstruction.md)

## Media and pricing

Check [embedding inputs and limits](models.md#embeddings) for image, video, audio and PDF support by model. Counting separate frames gives an estimate for some image-capable models. It does not establish native video support. [Processor sources and assumptions](multimodal.md) · [Video reads](application.md#choosing-a-video-rule)

[OpenAI Responses](studies/openai-requests.md#pdf-uncertainty) estimates PDF tokens from selectable text, file detail and recognizable page layouts. Chat and standalone PDFs retain the fixed page allowance. [Claude Messages](studies/claude-messages.md#images-and-pdfs) estimates visual patches from page geometry and adds the extracted text. Check for missing text, estimated citations and other warnings. [Gemini generation](studies/gemini-media.md) varies by model, resolution and page geometry. [Gemini Embedding 2](studies/speech-and-frontier.md#gemini-embedding-2) uses 258 tokens per page with OCR off.

The [bundled price sheet](../data/pricing.json) lists rates and context tiers where available. [Accounting rules and sources](architecture.md#evidence-and-catalog-maintenance)

## Count one query and candidate

The [reranker inventory](models.md#rerankers) lists the default format for each text pair. [Count a pair](application.md#reranking) before padding or truncation. A pair includes the query and any instructions, even when the same query is reused for many candidates.

For document processing, retrieval, speech and text generation, see the [Microsoft and NVIDIA profiles](studies/microsoft-and-nvidia.md). That guide separates raw tokenizer results from request templates, encoder positions and provider billing.

## Count one user message

A [single-user count](models.md#single-user-prompts) includes the model’s framing. A local template can reproduce a specific checkpoint exactly, while a hosted route can add its own instructions or use a different template.

- **Checkpoint templates.** Compare the defaults for [A.X](studies/korean-tokenizers.md#checkpoint-prompts), [Mistral](studies/mistral-processors.md) and [Kimi](studies/kimi-processors.md). Kimi's Cloudflare and OpenRouter profiles have different counts.
- **Hosted estimates.** See [Claude by model](studies/claude-messages.md), [DeepSeek, GLM and GPT](studies/route-framing.md#deepseek-glm-and-gpt), [Astra and Ember](studies/model-gaps.md#evidence-for-estimates) and [seven other route comparisons](studies/route-framing.md). Check the endpoint and message shape before applying a result.

To reproduce the Qwen example, install its tokenizer once with `python -m tocolo.cache --cache ./tokenizers install qwen3.7-plus`. Counting then runs offline.

```python
from tocolo import Counter

with Counter("qwen3.7-plus", cache="./tokenizers") as model:
    text = "What are the three laws of thermodynamics?"
    assert model.text(text)["tokens"] == 9
    assert model.user_message(text)["tokens"] == 19
```

You can fit an optional calibration to complete single-user counts for a particular model and workload. [Gemini chapter-disjoint results and Python example](studies/reading-validation.md#workload-calibration-for-gemini)

Rust exposes `Counter::user_message`, Node and TypeScript expose `userMessage`, and the CLI accepts `user-message`. Hosted model IDs return estimate quality. The two recorded Qwen 3.8 Max requests each used four fewer tokens than the default checkpoint template. [Supported models and accuracy](studies/user-messages.md)

## Count speech locally

Use the model ID, the number of PCM frames in one clip, its sample rate in Hz and the direction relative to the model (with optional resampling via `audio_resampled`). You can also pass raw bytes or a local WAV, FLAC, OGG/Opus, or MP3 file (`audio_bytes`/`audio_file`, `wav_bytes`/`wav_file`). [Gemini generation inputs](studies/gemini-media.md#build-a-request) with a tiled or resolution processor also support uncompressed AIFF and single-stream Ogg Vorbis. Audio counting requires no tokenizer download.

```python
from tocolo import Counter

with Counter("gpt-realtime-2.1") as model:
    print(model.audio(240_000, 24_000, "input"))   # 100 estimated audio tokens
    print(model.audio(240_000, 24_000, "output"))  # 200 estimated audio tokens

with Counter("Qwen/Qwen3-ASR-1.7B-hf") as model:
    print(model.audio(160_000, 16_000, "input"))   # 130 encoder positions
```

Ming‑3.0‑TTS 0.5B counts 125 acoustic prompt positions for ten seconds of reference audio supplied with its transcript. Both the 0.5B and Tiny checkpoints estimate generated audio positions and have separately installable text tokenizers. [Ming examples and codec comparisons](studies/speech-and-frontier.md#ming-30-tts)

Breeze TTS 2 and Fish Audio S2 Pro count reference-audio or generated codec positions and tokenize synthesis text locally. [Audio units, sample rates and codec verification](studies/speech-and-frontier.md#breeze-tts-2-and-fish-audio-s2-pro)

Qwen Audio 3.1 ASR Flash estimates 125 input audio positions for ten seconds of speech. [Comparison against two published WAV requests](studies/speech-and-frontier.md#qwen-audio-31-asr-flash)

Boson Higgs TTS 3 estimates 250 generated codec frames for ten seconds of speech. Its published tokenizer counts the synthesis text separately. [Higgs decoder checks and model IDs](studies/speech-and-frontier.md#boson-higgs-tts-3)

NVIDIA Nemotron 3.5 Transcribe uses 125 audio positions for a ten-second 16 kHz mono clip. [Checkpoint verification](studies/speech-and-frontier.md#nvidia-nemotron-35-transcribe)

At 10 seconds, Salesforce SOV-Transcribe-1 consumes 375 input audio positions and Gradium Phonon 31M English produces an estimated 125 output latent frames. Both models have separately installable raw-text tokenizers. [Processor and decoder comparisons](studies/speech-and-frontier.md#salesforce-transcription-and-gradium-synthesis)

Muse Spark Open counts 125 audio positions for ten seconds of mono 24 kHz audio. Distil-Whisper Large v3 and v3.5 count 1,500 positions for one padded 30-second window. [Muse Spark Open and Distil-Whisper verification](studies/speech-and-frontier.md#muse-spark-open-and-distil-whisper)

Voxtral TTS 2603 accepts a preset voice in `Counter::speech_request`. Its full input count includes the text, voice positions and request markers. [Preset voice examples](studies/mistral-processors.md#voxtral-speech-synthesis)

Rust exposes `Counter::audio`, `Counter::audio_resampled`, `Counter::audio_bytes`, `Counter::audio_file`, `Counter::wav_bytes`, and `Counter::wav_file`. Python, Node/TS and Ruby expose corresponding native operations. WebAssembly takes metadata or bytes through `audioJson`, `audioBytesJson` and `wavBytesJson`. Whisper Large v2, Large v3 and Large v3 Turbo count transcript tokens and the 1,500 encoder positions in one padded window of up to 30 seconds. [Whisper verification](studies/speech-and-frontier.md#whisper-large-v3-and-large-v3-turbo) NVIDIA Parakeet TDT v2 and v3 count transcript tokens and valid audio encoder positions with their checkpoint frontends. [Parakeet examples and measurements](studies/speech-and-frontier.md#nvidia-parakeet-tdt) Meta Muse Voice Transcribe counts an acoustic token for each complete 80 ms chunk. [Muse streaming rules](studies/speech-and-frontier.md#meta-muse-voice-transcribe) Cohere Transcribe counts valid encoder positions and Gemma 4 E2B, E4B and 12B count audio placeholders. [Shared processor comparisons](studies/speech-and-frontier.md#cohere-transcribe-and-gemma-4) Canary-Qwen and StepAudio 3 Gen also have local profiles. [Audio units and verification](studies/speech-and-frontier.md#canary-qwen-whisper-large-v2-and-stepaudio-3-gen) The 118 audio-capable IDs include 106 with input profiles and 42 with output profiles. Thirty support both directions. Coverage spans OpenAI, Gemini, Qwen, Fish, Mistral, Microsoft, NVIDIA, Kakao, Salesforce, Gradium, Meta, Distil-Whisper, Xiaomi, Google Gemma, Cohere, Boson, BreezeBlue, StepFun and inclusionAI. At 10 seconds, Voxtral Small Transcribe 3 estimates 125 audio positions, while the Voxtral Small 2507 processor pads the clip to 375. [Voxtral examples and processor tests](studies/voxtral.md) The Gemini audio-understanding profile targets the Gemini Developer API. Qwen Omni 3.8 uses the default mono processing mode. Each result identifies the counting method. [Audio directions by model](models.md#audio) · [Qwen rates, Gemini measurements and a cross-provider text comparison](studies/multimodal-recordings.md) · [Speech rules, Amazon Ergo and Artificial Analysis coverage](studies/speech-and-frontier.md)
