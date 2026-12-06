# Catalog coverage and measurement history

The December 6, 2026 catalog contains **424 identifiers**. These include provider aliases, snapshots, and open-weight repositories. Of the entries with known release dates, 123 fall between June 5 and December 5, 2026. The catalog covers generation, reasoning, embeddings, reranking, transcription, translation and speech synthesis. Each entry reports its text backend and supported media calculations. [Browse all 424 IDs by provider and counting method](models.md) · [Machine-readable catalog](../data/models.json)

| Raw text backend | IDs | Behavior |
| --- | ---: | --- |
| Bundled OpenAI encoding | 39 | Exact ordinary-text counts for the published encoding, including GPT-5.x, GPT-4o, o-series, OpenAI embeddings and the original Inkling Tinker profiles |
| Pinned model tokenizer | 159 | Exact raw counts for the installed artifact, including Cohere embedding, reranking and transcription tokenizers |
| Reconstructed Claude tokenizer | 20 | Bundled model-specific estimates derived from measured vocabularies and boundary rules |
| Published reference or corresponding checkpoint | 90 | Estimates using the pinned local reference, including 19 Gemini SDK mappings, the DashScope Qwen Max reference, Kimi, Qwen, MiniMax, GLM, Mistral and Nemotron |
| Inferred tokenizer or documented base configuration | 57 | Forty-four select family artifacts, including the Gemini 3 Pro reference for Gemini 3.1 Flash Live and TTS. Seven GPT IDs have direct measurements, four healthcare configurations inherit those estimates and two deprecated Daybreak aliases use the encoding of their documented base models |
| Partial reconstruction or measured proxy | 29 | Muse Spark Open, Muse Wonder and Muse Ember use Llama 4 Maverick. Step 5 uses the Step 5 Preview tokenizer. Sonar Reasoning Pro uses a measured Llama 3.3 estimate. Sonar Deep Research uses DeepSeek-R1. Grok 4.3 and two Grok 4.20 chat routes use Grok 2 merge ranks for ASCII words. Grok 4.5–4.7 apply measured rules for emoji, box drawing and mathematical alphanumerics to o200k_base. Gemini 4 Argon, Carbon and Hydrogen use a vocabulary reconstructed from public token usage. Gemini 4 Neon uses Gemma 2. First-generation Nova models count each ASCII digit separately. Nova 2 Lite uses a measured Cohere Command A+ estimate. Mistral Embed uses Mistral’s v1 SentencePiece vocabulary. Three Qwen routes and two Gemini Flash aliases use partial family mappings. Additional recordings support partial mappings for Magistral Medium, GLM-4.5-Flash and Qwen3-VL-Plus |
| General proxy | 30 | Thirty speech and audio API IDs use the generic raw-text estimate. [46 candidate tokenizers compared for Grok and Sonar](studies/remaining-candidates.md#screening-the-installed-tokenizer-catalog) |

Grok 4.20 Multi-Agent inherits the single-agent estimate for visible text. All 152 original generic IDs now have a model-specific method when their assets are installed. Public evidence varies by model. [Model-by-model scores on 137 common prompts](studies/cohort-accuracy.md) · [Grok deployment modes and limits](studies/remaining-candidates.md#grok-420-deployment-modes) · [Original 314 identifiers in 1.1.0](evidence/model-ids-1.1.0.txt)

MiMo V2.6 Flash and Pro support exact raw text counts for the two RL checkpoints and measured estimates for three hosted routes. The checkpoints also support local audio patch counts. [MiMo text and audio measurements](studies/speech-and-frontier.md#xiaomi-mimo-v26) · [Ten-model comparison on the same 20 held-out tasks](studies/openrouter-task-study.md)

For Thinking Machines, use `thinkingmachines/Inkling-2-Small` with Hugging Face checkpoints. Use the Lexcount ID `tinker/thinkingmachines/Inkling-2-Small` for the Tinker SDK's ordinary-text counting rules. The same choice exists for Inkling, Inkling-Small and Inkling-2-Mini. [Tokenizer comparisons and provisioning](studies/inkling.md)

Gemini 4 Argon, Carbon and Hydrogen also support estimates for a single text-only Vertex user message. [Accuracy by route, including Neon](studies/gemini4-and-qwen.md#reconstructed-gemini-4-vocabulary)

A replay of 33 OpenRouter routes compares the change in input tokens when switching between the same prose, code and mixed-text samples. [Shared request results](studies/proxy-coverage.md#shared-openrouter-requests)

Eight additional ordinary-text SDK comparisons and ten single-user template replays are available. [Per-model accuracy and remaining differences](studies/prompt-templates.md)

All four Gemini 4 models returned identical input counts for each of 36 prompts on three OpenRouter providers. The local reconstruction overcounted single-user inputs by one to nine tokens on this workload. [Twelve-route comparison](studies/gemini4-and-qwen.md#the-same-prompts-on-twelve-gemini-routes)

A missing external tokenizer also uses a labeled proxy by default. Set `Options { exact_text: true, ..Default::default() }` to require an exact raw-text backend. Unknown identifiers and corrupt installed artifacts produce errors. Special tokens added by request templates, embedding prefixes, paired reranker formatting, prior turns, tool schemas and hidden reasoning require the caller's serialization or provider accounting. The number describes the supplied content.

[Sonar Reasoning Pro recordings](studies/sonar-history.md) All 152 IDs were evaluated on 137 shared prompts across three suites. The 50-prompt diagnostic suite includes archived hosted measurements for 59 IDs and SDK or checkpoint comparisons for 77 IDs. Together they cover 111 distinct IDs. The evaluation gives per-model counts, the previous baseline, and separate comparisons against archived provider usage. [Nova 2 Lite input and reply measurements](studies/nova2-recordings.md) · [Gemini Live and Sonar](studies/live-and-sonar.md) · [Grok word boundaries](studies/grok-words-and-remaining-models.md) · [Evidence for the previous 16 changes](studies/specialist-validation.md) · [Common-prompt results and limits](studies/proxy-coverage.md) · [Diagnostic and embedding results](studies/diagnostic-validation.md) · [Hosted tokenizer comparisons](studies/hosted-validation.md) · [Gemini 4 and Qwen Max comparisons](studies/gemini4-and-qwen.md) · [Recent GPT, MiniMax and Gemini measurements](studies/frontier-validation.md) · [Qwen Character, Qwen Flash and Gemini alias measurements](studies/qwen-character-and-gemini-aliases.md) · [Claude and Gemini reconstruction](studies/reconstruction.md)

**126 IDs** have documented image formulas. Twelve Kimi IDs count visual positions using Moonshot’s checkpoint-specific patch budgets. Twenty-one Mistral IDs count rescaled image patches and row markers. GPT models use model-specific tile or patch rules and detail levels. Claude uses the applicable 28-pixel patch tier. Gemini 2.0/2.5/3/4 multimodal models use tiled 768-pixel (258 tokens/tile) sizing, Gemma 4 models use 896-pixel vision crops, Qwen VL/Omni models use 28-pixel patch grids, and Llama 4 Scout/Maverick use 336-pixel tiles plus overview tokens. **68 IDs** support native PDFs across Claude (selectable text + 1,568 visual allowance/page), OpenAI vision models (selectable text + tile/patch visual allowance/page, with `scanned_warning` when selectable text is empty), Gemini 2.0/2.5/3/4 (258 tokens/page), and Gemini Embedding 2 (258 tokens per image or PDF page with OCR off, 25 audio tokens/s). [Embedding request replays](studies/speech-and-frontier.md#gemini-embedding-2) **233 IDs** carry bundled offline pricing from `models.dev` (including 41 models with exact long-context thresholds and multi-step context tiers). Unsupported model/modality combinations return an error. [Accounting rules and sources](architecture.md)

## Count one user message

Ninety-seven identifiers support a complete single-user request, including eighteen Claude identifiers. Twenty-four Mistral identifiers support the default request from mistral-common. The OpenRouter identifier `mistralai/mistral-large-4-0` uses the measured Mistral provider frame. [Mistral checkpoint and hosted measurements](studies/mistral-processors.md) The Claude counter matched 38/38 public gateway receipts and 217/217 common-prompt measurements. [Claude results by model](studies/claude-messages.md) DeepSeek V4.1 Flash and GLM‑5.3 Flash count the exact default checkpoint prompt and estimate four hosted aliases. [Checkpoint and hosted comparisons](studies/route-framing.md#deepseek-glm-and-gpt) Seven GPT routes use the measured Responses frame. MiniMax M4 uses its measured chat frame. Six Amazon Ergo identifiers use Amazon’s checkpoint template. Sixteen cover Qwen, NVIDIA and Gemini. GLM-5.4 supports the measured Z.ai Coding Plan Responses frame. Six further profiles cover specific OpenRouter configurations, including Bedrock Global for Amazon Ergo. [Seven-route comparison and independent checks](studies/route-framing.md) Kimi supports the four published checkpoint templates plus specific hosted profiles. The Cloudflare K3.1 Pro and OpenRouter Moonshot non-thinking routes have different prompt counts. [Kimi profile selection and examples](studies/kimi-processors.md) Install any required tokenizer once and call the method in-process. [Shared English and Japanese comparisons](studies/reading-validation.md)

```python
from lexcount import Counter

with Counter("qwen3.7-plus", cache="./tokenizers") as model:
    text = "What are the three laws of thermodynamics?"
    assert model.text(text)["tokens"] == 9
    assert model.user_message(text)["tokens"] == 19
```

You can fit an optional calibration to complete single-user counts for a particular model and workload. [Gemini chapter-disjoint results and Python example](studies/reading-validation.md#workload-calibration-for-gemini)

Rust exposes `Counter::user_message`, Node and TypeScript expose `userMessage`, and the CLI accepts `user-message`. Hosted model IDs return estimate quality. The two recorded Qwen 3.8 Max requests each used four fewer tokens than the default checkpoint template. [Supported models and accuracy](studies/user-messages.md)

## Count speech locally

Use the model ID, the number of PCM frames in one clip, its sample rate in Hz and the direction relative to the model. You can also pass a local WAV file. Audio counting requires no tokenizer download.

```python
from lexcount import Counter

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

Rust exposes `Counter::audio` and `Counter::wav_file`. Node exposes `audio` and `wavFile`. Whisper Large v2, Large v3 and Large v3 Turbo count transcript tokens and the 1,500 encoder positions in one padded window of up to 30 seconds. [Whisper verification](studies/speech-and-frontier.md#whisper-large-v3-and-large-v3-turbo) NVIDIA Parakeet TDT v2 and v3 count transcript tokens and valid audio encoder positions with their checkpoint frontends. [Parakeet examples and measurements](studies/speech-and-frontier.md#nvidia-parakeet-tdt) Meta Muse Voice Transcribe counts an acoustic token for each complete 80 ms chunk. [Muse streaming rules](studies/speech-and-frontier.md#meta-muse-voice-transcribe) Cohere Transcribe counts valid encoder positions and Gemma 4 E2B, E4B and 12B count audio placeholders. [Shared processor comparisons](studies/speech-and-frontier.md#cohere-transcribe-and-gemma-4) Canary-Qwen and StepAudio 3 Gen also have local profiles. [Audio units and verification](studies/speech-and-frontier.md#canary-qwen-whisper-large-v2-and-stepaudio-3-gen) The 92 audio-capable IDs cover 80 input and 42 output profiles across OpenAI, Gemini, Qwen, Fish, Mistral, NVIDIA, Salesforce, Gradium, Meta, Distil-Whisper, Xiaomi, Google Gemma, Cohere, Boson, BreezeBlue, StepFun and inclusionAI. At 10 seconds, Voxtral Small Transcribe 3 estimates 125 audio positions, while the Voxtral Small 2507 processor pads the clip to 375. [Voxtral examples and processor tests](studies/voxtral.md) The Gemini audio-understanding profile targets the Gemini Developer API. Qwen Omni 3.8 uses the default mono processing mode. Each result identifies the counting method. [Audio directions by model](models.md#audio) · [Qwen rates, Gemini measurements and a cross-provider text comparison](studies/multimodal-recordings.md) · [Speech rules, Amazon Ergo and Artificial Analysis coverage](studies/speech-and-frontier.md)
