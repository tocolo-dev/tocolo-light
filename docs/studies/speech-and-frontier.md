# Speech and recent model coverage

[Check supported audio models by direction and unit](../models.md#audio). A position in an audio encoder, a text placeholder and a billable token can have different meanings.

For [Gemini Transcribe 1](https://ai.google.dev/gemini-api/docs/models/gemini-transcribe-1) and [Gemini Transcribe Live 1](https://ai.google.dev/gemini-api/docs/models/gemini-transcribe-live-1), count one recording or continuous session at a time. The [published price examples](https://ai.google.dev/gemini-api/docs/pricing#gemini-transcribe-1) assume 25 input tokens per second. Ten seconds therefore produce an estimate of 250 audio tokens. Use the actual transcript length for output pricing. The published 175 tokens per minute is only an example. The recording limit is eight hours, reduced to 15 minutes if you enable diarization. Check that shorter limit in your application. The live limit is ten minutes per session. Neither model publishes a combined context window, so a known per-side overflow returns false and otherwise `fits` is unknown.

Version 1.12.0 adds local audio counting for 24 identifiers. Seventeen accept audio input and twenty support audio output. Count each contiguous clip once, using its PCM frames per channel and sample rate. For a stream, accumulate frames before rounding. WAV files supply those numbers from their header. Audio calculations work with an empty tokenizer cache. Version 1.13.0 extended this to 52 identifiers. Version 1.15.0 covers 61, including two October releases on the Artificial Analysis transcription leaderboard. [Voxtral audio accounting](voxtral.md) [Current identifiers and directions](../models.md#audio) · [Additional Qwen and Gemini measurements](multimodal-recordings.md)

| Model or task | Local count for 10 seconds | What the result measures |
| --- | ---: | --- |
| OpenAI Realtime, including 2.1 | 100 input or 200 output | Estimated audio tokens in a user or assistant message. Supply the duration retained after voice activity detection. |
| OpenAI GPT-Audio 1.5 and mini, GPT-4o mini TTS | 200 output for GPT-Audio or 250 for mini TTS | Estimated audio output based on observed rates in published recordings. |
| Gemini Live and Live Translate | 250 in either direction | Estimated audio tokens for the clip. Translation has separate input and output contributions. |
| Gemini Transcribe and TTS | 250 input for Transcribe or 250 output for TTS | Transcript and prompt text can be counted separately using the model’s text backend. |
| Qwen3-ASR 0.6B and 1.7B | 130 input | Audio placeholder positions for one 16 kHz mono clip in the pinned Transformers processors. |
| Fish Audio Drama 3 | 216 input or estimated output | Semantic frame positions for 44.1 kHz mono audio. Each position has ten codebook entries. |

The Realtime estimates round the published rate up once per clip. A full session can include message markers, transcripts, previous turns and cached tokens. The rates apply to accepted user audio and generated assistant audio. [OpenAI Realtime accounting](https://developers.openai.com/api/docs/guides/voice-latency-cost) · [Artificial Analysis speech-to-speech index](https://artificialanalysis.ai/articles/announcing-the-artificial-analysis-speech-to-speech-index/)

An independent public test recorded 24 outputs per model for GPT-Realtime 2.1, 2.1 mini, GPT-Audio 1.5 and GPT-Audio mini. All four yielded 20 audio output tokens per second. This supports our output estimate across both API families. The 21 successful GPT-4o mini TTS streams had a median of 24.7 tokens/s. Tocolo uses 25/s for that model. The test published grouped results, so individual error distributions cannot be replayed from that table. [Public OpenAI speech measurements](https://mxchat.ai/openai-tts-pricing-chatbot-test/)

Google publishes a 25-token/s rate for Live context, Transcribe, both translation directions and TTS output. The implementation rounds up once per clip for the supported directions. Enabling thinking or input transcription can add other usage. Flash 3.1 Live and TTS use an estimated text tokenizer from their documented Gemini 3 Pro base. [Live session accounting](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/start-manage-session) · [Gemini model-specific metering](https://ai.google.dev/gemini-api/docs/pricing) · [3.1 TTS clarification](https://discuss.ai.google.dev/t/gemini-3-1-flash-tts-bills-audio-tokens-for-minutes-of-digital-silence/183200/8) · [DeepMind model card](https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-1-Flash-Audio-Model-Card.pdf)

For Gemini 2.5 Flash Preview TTS, six public recordings yielded 24.99 tokens/s in aggregate. The same September 24 study observed about 32 tokens/s on 3.1 and 3.8 TTS. Google later reported a production metering correction in October. The current implementation uses the documented 25/s. Accuracy against new, post-fix recordings remains unmeasured here. [September recordings](https://mxchat.ai/gemini-tts-pricing-tokens-per-second/) · [October production fix](https://discuss.ai.google.dev/t/gemini-3-1-flash-tts-bills-audio-tokens-for-minutes-of-digital-silence/183200/9)

Qwen pads a single clip to at least 8,000 samples. It then computes mel frames with a hop of 160 samples. Each full group of 100 mel frames occupies 13 positions. The last group contributes one position per eight mel frames, rounded up. This accounts for the minimum of seven positions, including when an empty clip is explicitly passed to the processor. An absent audio attachment contributes nothing. The count excludes audio start/end markers, transcript tokens, templating, automatic splitting and batch padding. Both checkpoint configurations have the same SHA-256. The Rust results matched Transformers on **56/56 lengths for each checkpoint**, from empty to just over 60 seconds. [AA speech recognition benchmark](https://artificialanalysis.ai/speech-to-text/models/qwen3-asr) · [Pinned processor](https://github.com/huggingface/transformers/blob/fbdb715c41eba47b8e507e3688f55a375be27b0e/src/transformers/models/qwen3_asr/processing_qwen3_asr.py) · [Observed counts](../evidence/speech-processor-results.json)

Fish Drama 3 encodes reference audio in groups of 2,048 samples, padding the last group. Its language model consumes one semantic code per group and its acoustic tower supplies nine residual codes. A rendered output clip gives an estimate of generated frames because trimming or concatenating chunks can remove frame boundaries. Its raw text tokenizer is also available separately. [Fish model card](https://huggingface.co/fishaudio/drama-3) · [Codec configuration](https://github.com/fishaudio/fish-speech/blob/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/fish_speech/configs/modded_dac_vq.yaml) · [Reference encoder length calculation](https://github.com/fishaudio/fish-speech/blob/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/fish_speech/models/dac/modded_dac.py#L910-L923)

The Artificial Analysis speech boards also track Qwen-Audio-3.1-TTS-Plus, Eleven v4 Turbo, Fish Audio S3 Pro and Grok Voice. They remain gaps in this release. The arena publishes comparable prices for synthesized speech and measures spoken quality. Inferring token counts from those prices would require additional evidence about each provider’s units. [AA native voice arena](https://artificialanalysis.ai/text-to-speech/leaderboard/provider-voice) · [AA speech-to-speech index](https://artificialanalysis.ai/articles/announcing-the-artificial-analysis-speech-to-speech-index/)

## NVIDIA Nemotron 3.5 Transcribe

Artificial Analysis lists Nemotron 3.5 Transcribe among its top three open-weight offline transcription models as of December 5, 2026. The local counter accepts one contiguous 16 kHz mono clip up to one hour. An hour occupies 45,000 of the 65,536 available positions before instructions, framing and transcription. It counts the audio positions inserted into the language model’s context. Transcript text uses the checkpoint’s separately installable tokenizer. The full request also includes a transcription instruction and template tokens. [Artificial Analysis transcription leaderboard](https://artificialanalysis.ai/speech-to-text/non-streaming) · [NVIDIA checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/tree/c889ab03f31f12d73b74227bc56f3d3b22ac1fa6)

The offline processor retains one spectrogram frame per complete 160 PCM samples and groups eight frames per audio position, rounding up the final group. A 1,280-sample clip occupies one position. It stays at one through 1,439 samples and reaches two at 1,440. Tocolo matched the number of audio placeholder IDs in the complete upstream prompt for all 66 tested lengths from zero to 60 seconds. The 137 common text inputs were compared separately with the published tokenizer. [Waveform lengths and expected counts](../evidence/nemotron-transcribe-results.json) · [Raw text results](../evidence/featured-text-results.json)

To replay the audio test, use Transformers 5.26.0 with PyTorch and NumPy and point `TOCOLO_LIBRARY` at the release build. The fetch flag downloads only the public processor and tokenizer files. Subsequent runs can use the same directory offline.

```sh
python scripts/eval/verify_nemotron_transcribe.py --sources ./sources/speech --fetch --output ./nemotron-transcribe-results.json
```

## Salesforce transcription and Gradium synthesis

Version 1.17.0 adds two checkpoints selected from Artificial Analysis’s open-weight speech boards. Both expose local raw-text tokenization and an audio count through the Rust, Python and Node packages. The audio methods work with an empty tokenizer cache. Each text tokenizer matched its pinned reference on **137/137** shared inputs (31 application prompts, 56 edge cases and 50 diagnostic strings). [ASR leaderboard](https://artificialanalysis.ai/speech-to-text/non-streaming/) · [TTS leaderboard](https://artificialanalysis.ai/text-to-speech/leaderboard/provider-voice/open-weights) · [Text comparisons](../evidence/featured-text-results.json)

| Model | Quantity returned | 10 seconds | Verification |
| --- | --- | ---: | --- |
| `salesforce-sovereign-intelligence/SOV-Transcribe-1` | Audio placeholder positions in a single 16 kHz mono transcription request | 375 | 36/36 waveform lengths matched the count of audio placeholder IDs in the checkpoint processor’s complete prompt. |
| `gradium/phonon-31m-en` | Estimated number of generated latent frames represented by the output clip | 125 | Decoding 13 sequences of known lengths with Gradium’s Mimi checkpoint and counting the resulting PCM recovered all 13 lengths. |

Salesforce reserves 375 positions per 30-second window. A submitted empty waveform occupies one window, and moving from 480,000 to 480,001 samples raises the count from 375 to 750. The count covers only the repeated audio positions. The transcription instruction, role and boundary tokens add to a full request. [Pinned Salesforce processor](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1/blob/505d8fae243924c0d8acdc622f7f0abab344eba3/processing_sovereignai_transcribe.py)

Gradium’s model generates one continuous latent vector per 80 ms of untrimmed speech. Its decoder produced 1,920 samples at 24 kHz for each latent. For edited or trimmed clips the library rounds the remaining duration up to a frame and reports an estimate. Text counting uses the published SentencePiece model on the supplied string. To account for a synthesis frontend that expands numbers or dates, pass its normalized text. [Checkpoint and frontend details](https://huggingface.co/gradium/phonon-31m-en/tree/8f7a37c94a4c58b04c8287300c53f11d2e208eae) · [Gradium codec](https://huggingface.co/gradium/phonon-mimi/tree/33519be1a8e61c6fa00c6e154e2d38e76a367919) · [Recorded lengths](../evidence/sov-phonon-results.json)

To reproduce the audio comparison, build the release library, set `TOCOLO_LIBRARY` and use Transformers 5.26.0 with PyTorch and NumPy. The first run downloads pinned public processor files and the decoder weights. Omit `--fetch` to replay from disk.

```sh
python scripts/eval/verify_sov_phonon.py --sources ./sources/speech --fetch --output ./sov-phonon-results.json
```

## Qwen Audio 3.1 TTS Next

For `qwen-audio-3.1-tts-next`, pass the duration of the originally generated audio to the output counter. The estimate is 200 tokens per second, rounded up once per clip. A published account gives five original duration and usage pairs. Tocolo reproduced all five, from 1,320 tokens for 6.60 seconds to 24,000 for 120 seconds. This check uses the author's reported numbers. The original audio and API receipts were unavailable for independent replay. The model's raw text counter uses the generic estimate. [Model release](https://www.alibabacloud.com/help/en/model-studio/newly-released-models) · [Five published comparisons](https://www.cnblogs.com/zzhoucheng/articles/23143650) · [Provider billing units](https://www.alibabacloud.com/help/en/model-studio/model-pricing)

Playback speed matters. In a published run at 1.6× speed, the rendered audio lasted about 5.3 seconds and usage was 1,688 tokens. Counting that shortened file yields about 1,060. Use the pre-speed duration when available. The separate Qwen Audio 3.1 TTS Plus model uses character billing and exposes token statistics. Its audio count remains unverified. [Playback-speed observation](https://www.cnblogs.com/zzhoucheng/articles/23143650) · [Plus and Flash usage fields](https://help.aliyun.com/en/model-studio/qwen-audio-tts-server-events)

## Amazon Ergo and the text leaderboard

Amazon published three checkpoints with byte-identical Hugging Face tokenizer JSON. Tocolo uses that tokenizer for raw text with automatic special-token insertion disabled. All three checkpoint IDs and all three Bedrock identifiers agreed on **137/137 shared prompts** with Amazon’s separate SentencePiece file. The HF tokenizer also recognizes 249 literal added tokens. The native counter matched all 249. The standalone SentencePiece file agreed on only 144 of them. In particular, a literal `<bos>` counts as one with the HF tokenizer and three with standalone SentencePiece. Bedrock routes retain estimate quality because request serialization and service-added tokens can change the total. [Amazon checkpoint](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26) · [Bedrock identifiers](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html) · [Model-by-model results and prompt count vectors](../evidence/featured-text-results.json)

On December 5, 2026 we reviewed the first 25 distinct model pages linked by the Artificial Analysis intelligence leaderboard in its default order, collapsing repeat reasoning configurations. Version 1.28.0 covers 24 of those 25 model pages, including Inkling 2 Small. The selection reflects the leaderboard order on that date. It does not measure adoption. [AA model leaderboard](https://artificialanalysis.ai/leaderboards/models/)

| Reviewed models | Catalog coverage |
| --- | --- |
| Claude Fable 5.2, Opus 5.5, Sonnet 5.5, Haiku 5.5 | Reconstructed text estimates |
| GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Terra | Measured text estimates |
| Gemini 4 Neon, Carbon, Hydrogen, Argon and Grok 4.7 | Partial tokenizer reconstructions or family estimates |
| MiniMax M4, Kimi K3.1 Pro, Qwen4 Max, GLM-5.4, DeepSeek V4.1 Flash 1017 | Model-specific text backends. DeepSeek’s served alias is `deepseek-flash`. |
| Amazon Ergo, Tencent Hy4, ERNIE 5.5 Flash Preview | Newly pinned checkpoint tokenizers |
| Inkling 2 Small | Published checkpoint and Tinker SDK tokenizer, verified separately. [Inkling comparisons](inkling.md) |
| Muse Wonder, Muse Ember and Step 5 | Measured tokenizer proxies and single-user counts. [Route comparisons](route-framing.md) |
| Muse Wonder Full | Unverified. The recordings for Muse Wonder identify a different model. |

The 17 artifact-backed IDs examined for this release each ran on the same 31 application prompts, 56 edge cases and 50 diagnostic strings. The report includes a count vector for each distinct tokenizer. A checkpoint match establishes raw-text implementation parity. Hosted accuracy requires paired provider evidence. [Comparison results](../evidence/featured-text-results.json) · [Earlier provider measurements](hosted-validation.md) · [Full inventory](../models.md)

## Reproduce the comparisons

Build the release library and set `TOCOLO_LIBRARY` to its absolute path. For the text check, install Python tokenizers 0.22.2, sentencepiece 0.2.3 and mistral-common 1.13.1. Provision the entries with an artifact in `data/featured_models.json` using `scripts/fetch_tokenizer.py`. Download the pinned Ergo SentencePiece file and the shared Qwen processor configuration from the linked checkpoints. For the audio check, install Transformers 5.26.0, PyTorch, librosa and NumPy. The diagnostic download reads public test strings. Subsequent runs can use the same directory offline. [Ergo SentencePiece file](https://huggingface.co/Amazon-FMR/Ergo/resolve/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/tokenizer.model) · [Qwen processor configuration](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf/resolve/bcd2b5b7f32b480ab5790554cfa8347f246a14f3/processor_config.json)

```sh
python scripts/eval/verify_featured_text.py --cache ./tokenizers --diagnostics ./diagnostics --fetch \
    --ergo-sentencepiece ./tokenizer.model --output ./featured-text-results.json
python scripts/eval/verify_speech.py --processor-config ./processor_config.json --output ./speech-processor-results.json
```

## Whisper Large v3 and Large v3 Turbo

Use `openai/whisper-large-v3` or `openai/whisper-large-v3-turbo` to count the raw decoder tokens of a supplied transcript with its pinned tokenizer. For audio input, `audio` and `wav_file` count the padded encoder positions in one submitted mono 16 kHz inference window, up to and including 30 seconds. The default feature extractor pads this window to 3,000 mel frames. The convolutional frontend produces 1,500 positions. This includes an explicitly submitted empty window. For long recordings, sum the windows actually passed to the encoder, including any overlaps. The inference strategy determines their number. Decoder generation, timestamps and service billing are separate quantities. [Large v3 checkpoint](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) · [Turbo checkpoint and long-form strategies](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) · [Artificial Analysis transcription leaderboard](https://artificialanalysis.ai/speech-to-text/non-streaming/)

For each model the count matched the output shape of the Transformers feature extractor and its two encoder convolutions on 12 lengths, including empty input, feature-hop boundaries, and the final sample before 30 seconds. The check uses the real frontend configuration with shape-only convolution weights. Both transcript counters also matched Hugging Face Tokenizers on all 137 shared text prompts. [Audio verification and pinned configurations](../evidence/whisper-results.json) · [Transcript verification](../evidence/featured-text-results.json)

```sh
python3 scripts/eval/verify_whisper.py --sources ./sources --fetch --output whisper.json
```

### Recent leaderboard models with limited counting evidence

Artificial Analysis also tracks Fun-Realtime-ASR-preview and Xing-Audio4.0-ASR-Preview. Alibaba documents audio-duration billing for Fun-ASR Realtime. For Xing, the technical report gives a 50 Hz intermediate encoder representation and describes a separate adapter, CTC vocabulary and LLM. Neither source establishes a final token count for the hosted request. These routes remain outside the audio-token catalog. [Artificial Analysis leaderboard](https://artificialanalysis.ai/speech-to-text/non-streaming/) · [Alibaba metering](https://www.alibabacloud.com/help/en/model-studio/model-pricing) · [Xing technical report, sections 3.1–3.3](https://arxiv.org/html/2612.01575v1)


## NVIDIA Parakeet TDT

Artificial Analysis tracks NVIDIA Parakeet TDT 0.6B v2 and v3 on its non-streaming speech recognition leaderboard. Choose the checkpoint ID for the frontend your application runs. Both accept 16 kHz mono audio. The audio counter measures valid encoder positions for one clip. For transcript length, pass the transcript to the text counter with the checkpoint’s tokenizer installed. Decoding a waveform can produce different transcripts, and a provider can charge by duration. [Artificial Analysis speech recognition](https://artificialanalysis.ai/speech-to-text/non-streaming) · [v2 checkpoint](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2/tree/c00e38779b028d48624b08ab3d9909952db43901) · [v3 checkpoint](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/tree/541d1f99c6b0c3cd0b11a95167540bb8edefd82b)

| Single clip | v2, checkpoint NeMo 2.4.0rc0 | v3, checkpoint Transformers frontend |
| --- | ---: | ---: |
| 256 samples | Too short for reflect padding | 1 |
| 257 samples | 1 | 1 |
| 1,280 samples (80 ms) | 2 | 1 |
| 160,000 samples (10 s) | 126 | 125 |

The v2 frontend includes the final centered spectrogram frame and uses reflection at clip boundaries. Its symmetric, strided convolutions reduce eight mel frames to one encoder position. The v3 Transformers frontend marks complete 160-sample hops as valid before subsampling. Those two conventions can differ by one position on the same audio. Streaming and hosted batch preprocessing can use other conventions. [NeMo feature extraction](https://github.com/NVIDIA-NeMo/NeMo/blob/87b5b2a9f757a4dfdb8c7ed2afc0f228a61985c9/nemo/collections/asr/parts/preprocessing/features.py) · [NeMo subsampling](https://github.com/NVIDIA-NeMo/NeMo/blob/87b5b2a9f757a4dfdb8c7ed2afc0f228a61985c9/nemo/collections/asr/parts/submodules/subsampling.py) · [v3 processor configuration](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/blob/541d1f99c6b0c3cd0b11a95167540bb8edefd82b/processor_config.json)

We tested the same 68 clip lengths per model. For v2, Rust agreed with PyTorch spectrogram and convolution shapes on 61 accepted lengths and rejected the same seven short clips. For v3, Rust matched the Transformers encoder attention mask on all 68. Each transcript tokenizer matched its checkpoint reference on 31 common texts, 56 edge cases and 50 diagnostics. The v2 SentencePiece file served by the installer is byte-identical to the one in NVIDIA’s original NeMo archive. Both tokenizer assets carry CC BY 4.0 and are installed separately. [Audio results](../evidence/parakeet-results.json) · [Transcript results](../evidence/featured-text-results.json) · [Artifact provenance](../../data/artifacts.json)

With the release library built and `TOCOLO_LIBRARY` set, run the audio replay using PyTorch 2.15.0, Transformers 5.26.0 and PyYAML. The first run downloads only small configuration files and the first 2 MiB of the v2 archive. A populated source directory supports offline replay.

```sh
python scripts/eval/verify_parakeet.py --sources ./parakeet --fetch --output ./parakeet-results.json
```

## Muse Spark Open and Distil-Whisper

For Meta’s October 2026 Muse Spark Open checkpoint, pass the mono waveform length at 24 kHz. A 10-second clip contributes **125 audio positions**. One additional sample raises the count to 126. The counter covers the audio embeddings only. A complete request also contains the surrounding audio markers and chat framing. The Rust formula matched the audio marker expansion in Transformers 5.26.0 on **19/19** clip lengths from zero to one minute. Each clip shared a padded batch with a longer clip to check that only its own samples contributed. [Artificial Analysis](https://artificialanalysis.ai/models/muse-spark-open/) · [Processor description](https://huggingface.co/blog/meta-muse-spark-open) · [Audio and text results](../evidence/muse-spark-results.json)

The same model ID accepts raw text. With the Llama 4 Maverick tokenizer installed, its estimate matched **50/50** published YFarmX content counts for the October 17 route. The bundled generic estimate matched 28/50 and missed by up to 19 tokens. Those observations motivated the mapping. Independent deployment-wide equivalence and the token IDs are unverified. [Public text measurements](https://yfarmx.com/api/model-compare?a=meta%2Fmuse-spark-open&b=openai%2Fgpt-4o) · [Source methodology](https://yfarmx.com/ai/models/methodology/)

Artificial Analysis also benchmarks the Distil-Whisper family. Tocolo supports the `distil-whisper/distil-large-v3` and `distil-whisper/distil-large-v3.5` checkpoints explicitly. Each matched the upstream encoder width on **12/12** mono 16 kHz waveforms up to 30 seconds. A 10-second inference window pads to 1,500 positions. For a longer file, count each window the application actually submits. Each checkpoint's transcript tokenizer matched all **137** common text inputs. Audio positions measure encoder input size. They do not predict the number of words or tokens a transcription will produce. [Artificial Analysis speech entry](https://artificialanalysis.ai/speech-to-text/models/distil-whisper) · [Encoder measurements](../evidence/whisper-results.json) · [Transcript measurements](../evidence/featured-text-results.json)

With the release library built, set `TOCOLO_LIBRARY` to its absolute path and run the following commands. The Muse verifier uses Transformers 5.26.0 and NumPy. External tokenizer files are fetched separately. Subsequent verification can use the local source and tokenizer caches offline.

```sh
python scripts/fetch_tokenizer.py meta-models/Muse-Spark-Open-816B-A42B --cache ./tokenizers
python scripts/eval/verify_muse_spark.py --cache ./tokenizers --sources ./sources --fetch --output muse.json
python scripts/eval/verify_whisper.py --sources ./sources --fetch --output whisper.json
```

## Xiaomi MiMo V2.6

Use `XiaomiMiMo/MiMo-V2.6-Flash-RL` or `XiaomiMiMo/MiMo-V2.6-Pro-RL` to count audio patches consumed by the checkpoint’s default SGLang processor. Supply PCM frames per channel after resampling to 24 kHz, or a WAV already at that rate. The processor averages channels. A 10-second clip contributes **63 audio patch positions**. Audio start and end markers add two more positions to the full prompt. [Xiaomi Flash checkpoint](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/tree/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92) · [Xiaomi Pro checkpoint](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/tree/c8cea722e6b03e0358b9e0ae3684b6d9c6fa01e8) · [SGLang waveform processor](https://github.com/sgl-project/sglang/blob/9930a293ee2bfc0ee0c0f76726a7f4b611420687/python/sglang/srt/multimodal/processors/mimo_audio.py)

The centered spectrogram includes the final hop. A clip of 3,839 samples occupies one patch, while 3,840 samples occupy two. Per checkpoint, Rust matched the reference on 22 accepted lengths up to one minute and rejected the same six clips of 480 samples or fewer. The reference ran the TorchAudio mel transform, then used SGLang’s length calculation and counted the audio placeholders it emitted. [Per-length results](../evidence/mimo-results.json)

Both checkpoints publish the same MIT-licensed text tokenizer bytes. All five identifiers matched that reference on 137 common texts. The three hosted estimates, `mimo-v2.6-flash`, `mimo-v2.6-pro` and `mimo-v2.6-pro-ultraspeed`, also matched 50/50 observed YFarmX diagnostic counts per route. The generic counter matched 13/50 on each. The hosted IDs currently expose raw text counting. [Official API model names](https://mimo.mi.com/docs/updates/model) · [Checkpoint comparison](../evidence/featured-text-results.json) · [Hosted results](../evidence/mimo-results.json) · [Independent Flash application prompts](openrouter-task-study.md)

To replay with Python 3.11+, PyTorch and TorchAudio 2.10.0, first build the release library and set `TOCOLO_LIBRARY` to its absolute path. The three hosted routes share a tokenizer digest, so provisioning one installs the bytes needed for all five.

```sh
python scripts/fetch_tokenizer.py mimo-v2.6-flash --cache ./tokenizers
python scripts/eval/verify_mimo.py --cache ./tokenizers --sources ./sources --fetch --output mimo.json
```

## Cohere Transcribe and Gemma 4

Artificial Analysis tracks Cohere Transcribe on its offline speech recognition board. The checkpoint publishes a transcript tokenizer and a Conformer acoustic encoder. The library also supports the three instruction-tuned Gemma 4 checkpoints that Google identifies as accepting audio. All four accept 16 kHz mono input and return a count from the sample length alone. [Artificial Analysis transcription leaderboard](https://artificialanalysis.ai/speech-to-text/non-streaming) · [Cohere model card](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) · [Google’s model card](https://huggingface.co/google/gemma-4-12B-it)

| Checkpoint | Quantity | 10 seconds | Clip handling |
| --- | --- | ---: | --- |
| `CohereLabs/cohere-transcribe-03-2026` | Valid encoder positions | 125 | Accepts one chunk up to 35 seconds. For longer recordings, count each energy-based split produced by the processor. |
| `google/gemma-4-E2B-it` and `google/gemma-4-E4B-it` | Audio placeholders in the language model input | 250 | The default processor retains at most the first 30 seconds of a clip. The first position appears at sample 161. |
| `google/gemma-4-12B-it` | Audio placeholders in the language model input | 250 | Counts each group of 640 samples, rounding up. The library enforces Google's 30-second model limit. |

We tested the same 65 waveform lengths on each checkpoint. E2B and E4B matched the placeholder IDs in all 65 processor outputs. For 12B, all 55 supported lengths matched. Its processor emitted positions for all ten longer inputs even though the model card specifies a 30-second window. For Cohere, all 63 single-chunk counts matched the Transformers encoder attention mask. Two longer recordings required multiple chunks. These units measure acoustic input. A transcription’s length depends on the actual words produced. [Waveform measurements and out-of-range cases](../evidence/gemma-cohere-audio-results.json)

For transcript or prompt text, the four raw counters matched their published tokenizer JSON on all 137 shared inputs per checkpoint. Cohere’s separately installed JSON has Git blob ID `1f12795ce362a755e87b129659019dacab0b5898` in both the original and the public copy. Cohere also distributes a standalone SentencePiece file. On the two-code-point input U+FFFD U+0743, it gives four tokens and the published JSON gives two. Select the checkpoint according to the tokenizer your application loads. [Text comparisons](../evidence/featured-text-results.json) · [Original Cohere files](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026/tree/d552dadc2922ba6f6c1f994f8db904d52dcaf942) · [Public copy of the JSON](https://huggingface.co/huggingface-mic/cohere-transcribe-03-2026-ungated-mic/tree/eaae4c2d36454a1d93da6f35f318dcc48420bd96)

Use Transformers 5.26.0, PyTorch, torchvision, Pillow and NumPy for the reference processors. The replay downloads the pinned configuration and tokenizer files on its first run. Set `TOCOLO_LIBRARY` to the release library and omit `--fetch` to repeat from disk.

```sh
python scripts/eval/verify_gemma_cohere_audio.py --sources ./speech --fetch --output ./gemma-cohere-audio-results.json
```

## Gemini Embedding 2

For `gemini-embedding-2`, count each image or rendered PDF page as 258 tokens. The PDF operation covers the default visual contribution with OCR disabled. It accepts up to six pages. For audio, the library estimates 25 tokens per second and rounds up once per clip, up to 180 seconds. These operations count individual inputs. In a combined request, Google applies one shared context limit of 8,192 tokens. [Google’s modality rules and limits](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/embeddings/get-multimodal-embeddings)

| Recorded input | Local count | Reported count |
| --- | ---: | ---: |
| 88,800 PCM frames at 24 kHz, 3.7 seconds | 93 | 93 |
| One-page PDF, no OCR | 258 | 258 |
| PNG with the caption “The Ruby logo” | 258 image + 3 text | 261 on both routes |
| Two English texts in one batch | 4 + 2 | 6 on both Google surfaces |

RubyLLM recorded the audio and PDF on Google through OpenRouter. Its Gemini Developer API recording of the same PNG supplies the image and text breakdown. Braintrust supplies the separate text batch on the Developer API and Vertex. One clip establishes agreement at this duration. The precise rounding on other fractional durations remains unmeasured. [Measurements, hashes and fixture paths](../evidence/embedding-media-results.json) · [RubyLLM archive](https://github.com/crmne/ruby_llm/tree/968f2a73b74e8f13c5e3ec08fb6e0bf07fe47661/spec/fixtures/vcr_cassettes) · [Braintrust archive](https://github.com/braintrustdata/braintrust-sdk-python/tree/f626c6fd4e630ed544606f6db16c79650008cc8d/py/src/braintrust/integrations/google_genai/cassettes/latest)

```sh
python scripts/eval/score_embedding_media.py --ruby ./ruby_llm --braintrust ./braintrust-sdk-python --cache ./tokenizers --output ./embedding-media-results.json
```

## Meta Muse Voice Transcribe

`muse-voice-transcribe-1.0` accepts mono PCM at the native 24 kHz sample rate. Meta describes one acoustic token per 80 ms chunk. Count the total sample frames delivered to the model across the stream. At 24 kHz, 1,920 frames contribute one acoustic token and ten seconds contribute 125. For a final incomplete chunk, Tocolo rounds up and reports estimate quality. Counting each WebSocket packet separately can overestimate. [Meta model architecture and Artificial Analysis launch ranking](https://research.meta.ai/blog/introducing-muse-voice-transcribe) · [API model identifier and sample rate](https://dev.meta.ai/docs/speech-to-text)

Meta’s public token-flow animation includes nine audio chunks spanning 0.72 seconds, an end-of-audio marker and five emitted words. Tocolo returns nine at 17,280 sample frames. This is an authored architecture example. Hosted usage on partial chunks remains unverified. The result covers audio alone. Control markers, generated transcript tokens and provider pricing use separate units. The raw-text method for this identifier remains generic. [Meta’s token-flow example](https://research.meta.ai/artifacts/introducing-muse-audio/streaming-asr-animation/v4/index.html) · [Local boundary checks](../../tests/audio.rs)

## Boson Higgs TTS 3

Artificial Analysis lists the model as Higgs Audio V3 TTS. Both `bosonai/higgs-tts-3-4b` and its former repository name `bosonai/higgs-audio-v3-tts-4b` select the same checkpoint. Pass the synthesis script to the text counter to count raw tokens. With the pinned tokenizer installed, both identifiers reproduced all 31 application prompts, 56 edge cases and 50 diagnostics. The external tokenizer is distributed separately by Boson under its research and non-commercial license. [Artificial Analysis speech leaderboard](https://artificialanalysis.ai/text-to-speech/leaderboard/provider-voice/open-weights) · [Pinned model card](https://huggingface.co/bosonai/higgs-tts-3-4b/blob/239f63fb7b02b1aa085f98d9efae5e35cc5523e8/README.md) · [Boson license](https://huggingface.co/bosonai/higgs-tts-3-4b/blob/239f63fb7b02b1aa085f98d9efae5e35cc5523e8/LICENSE)

For audio output, pass the duration of the original rendered clip. Ten seconds corresponds to **250 codec frames**, each containing eight codebook entries. Tocolo rounds a partial frame up and reports an estimate. Padding, trimming or changing playback speed can affect the estimate. The count excludes prompt markers and delay-pattern framing. We exercised the decoder graph on eight-codebook tensors of 16 known lengths from one frame through one minute. Every frame yielded 960 output samples at 24 kHz. Audio counting works with an empty tokenizer cache. [Frame-by-frame results](../evidence/higgs-audio-results.json) · [Pinned codec configuration](https://huggingface.co/bosonai/higgs-audio-v2-tokenizer/blob/815a03f1b57dcb5ae918db415f22cd0c8a6f0f54/config.json)

With the native library built and `TOCOLO_LIBRARY` set, run the verification with Transformers 5.26.0, PyTorch 2.10.0 and matching torchaudio. The first run downloads two JSON configuration files. Omit `--fetch` to replay offline.

```sh
python scripts/eval/verify_higgs_audio.py --sources ./sources/higgs --fetch --output ./higgs.json
```

## Qwen Audio 3.1 ASR Flash

The September 21 release of `qwen-audio-3.1-asr-flash` accepts recordings up to five minutes. The model's audio encoder and adapter produce one position per 80 ms. For a single clip Tocolo estimates 12.5 positions per second, rounding up the final partial frame. It returns a labeled estimate for the audio contribution. Transcript text uses the generic text counter. [Provider release history](https://www.alibabacloud.com/help/en/model-studio/newly-released-models) · [Technical report, section 3.4.2](https://qwenaudio.github.io/qwen-audio-3.1-asr/report-assets/technical-report.pdf#page=11) · [Request limits](https://www.alibabacloud.com/help/en/model-studio/non-realtime-speech-recognition-user-guide)

| Published 16 kHz mono WAV | PCM samples | Local audio positions | Documented input, audio only | Documented input, with text context |
| --- | ---: | ---: | ---: | ---: |
| English | 60,527 | 48 | 48 | 70 |
| Chinese | 99,650 | 78 | 78 | 100 |

The same two WAVs appear in the diarization examples with the same audio-only totals. The provider examples document two distinct clips and do not establish the service’s rounding on every length. The replay verifies the WAV bytes, computes the duration from each header and checks the model and usage in the accompanying requests and responses. [English examples](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-asr-http-api.md) · [Chinese examples](https://help.aliyun.com/zh/model-studio/qwen-audio-asr-http-api.md) · [Replay measurements](../evidence/qwen-asr-flash-results.json)

```sh
python scripts/eval/verify_qwen_asr_flash.py --sources ./sources/qwen-asr --fetch --output ./qwen-asr.json
```

## Breeze TTS 2 and Fish Audio S2 Pro

Breeze TTS 2 and Fish Audio S2 Pro ranked third and fifth on the December 6 Artificial Analysis open-weight speech board. Each checkpoint supports counts for raw synthesis text, reference audio and rendered output. With their pinned text tokenizers installed, both matched the reference tokenizer on all 137 shared inputs. Their tokenizer assets are downloaded separately and have model-specific research licenses. [Artificial Analysis open-weight speech leaderboard](https://artificialanalysis.ai/text-to-speech/leaderboard/provider-voice/open-weights) · [Text results](../evidence/featured-text-results.json) · [Breeze checkpoint and license](https://huggingface.co/BreezeBlue/Breeze-TTS-2/tree/3e28c5151381a722f1d8661b4118c298caa77aa4) · [Fish checkpoint and license](https://huggingface.co/fishaudio/s2-pro/tree/1de9996b6be38b745688de084d87a5633f714e4e)

| Model ID | Native PCM | Audio positions in 10 seconds | Codebook entries per position |
| --- | ---: | ---: | ---: |
| `BreezeBlue/Breeze-TTS-2` | 24,000 Hz | 125 | 16 |
| `fishaudio/s2-pro` | 44,100 Hz | 216 | 10 |

Breeze groups a reference clip into units of 1,920 samples, rounding up. We ran the released Qwen codec implementation with Breeze’s pinned configuration and random weights. Fourteen waveform lengths, from one sample through ten seconds, matched its encoder output shapes. Seven distinct code lengths also matched the decoder’s output lengths. Fish uses the S2 Pro DAC shared with Drama 3, with one position per 2,048 native samples. For both models, the output count is an estimate because a rendered clip may have been trimmed or concatenated. [Breeze codec results](../evidence/breeze-audio-results.json) · [Breeze reference-audio processing](https://github.com/breezeblue-ai/breeze-tts/blob/a43d19e718b322e1cb3b2aa66f6d37d7945f4b21/breeze_infer/audio.py) · [Fish inference configuration for both checkpoints](https://github.com/fishaudio/fish-speech/blob/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/API_FLAGS.txt)

To replay the Breeze comparison, install the Qwen TTS 0.1.1 reference package and Transformers 4.57.3, build the native library and set `TOCOLO_LIBRARY`. The fetch step downloads one JSON configuration file.

```sh
python scripts/eval/verify_breeze_audio.py --sources ./sources --fetch --output ./breeze.json
```

## Ming 3.0 TTS

Artificial Analysis lists Ming‑3.0‑TTS fourth on its open-weight provider-voice board on December 6, 2026. The publisher released two checkpoints in October. They use different text tokenizers and handle reference voices differently. Both tokenizers matched their pinned Hugging Face implementations on the same 137 raw text prompts. The count excludes the task prompt and control tokens. [Artificial Analysis speech arena](https://artificialanalysis.ai/text-to-speech/leaderboard/provider-voice/open-weights) · [Publisher’s initial release](https://github.com/inclusionAI/Ming-3.0-tts/commit/14c6e082161b7d8263909cfba2829661cc5cedc2) · [Text results](../evidence/featured-text-results.json)

| Checkpoint ID | Audio input | Audio output |
| --- | --- | --- |
| `inclusionAI/Ming-3.0-tts-0.5B` | Acoustic prompt positions for a nonempty reference waveform paired with its transcript | Estimated generated latent positions |
| `inclusionAI/Ming-3.0-tts-tiny` | The default reference-voice mode uses a speaker embedding. A duration-based prompt count is unavailable. | Estimated generated latent positions |

Count PCM frames at 44,100 Hz after resampling. The 0.5B reference runtime concatenates reference clips before padding them, so pass the combined length once for that mode. It inserts one acoustic prompt position for every four 882-sample hops, rounding up. A speaker-only request contributes no acoustic prompt sequence. Both decoders produce 3,528 samples per continuous latent position. Trimming silence or assembling rendered fragments makes the inverse count approximate. A ten-second clip gives 125 positions. Speech synthesis text alone cannot determine the eventual duration. [0.5B prompt preparation](https://github.com/inclusionAI/Ming-3.0-tts/blob/c88c023ea6ccc08fd1e7a1d289cb6246c21deff1/ming_tts.py) · [Tiny’s conditioning configuration](https://huggingface.co/inclusionAI/Ming-3.0-tts-tiny/blob/4eda056fd56d6e368514b6f0aac6271f6e486f6c/config.json)

We ran the published PyTorch codec code on CPU with random weights and reduced attention dimensions. The waveform framing, latent size, patching, upsampling and waveform reconstruction used the checkpoint settings. The native counter matched all 14 reference input lengths for 0.5B and all eight decoder length tests for each checkpoint. These tests verify how tensor lengths change through each codec. [Recorded lengths](../evidence/ming-audio-results.json) · [Reproduction script](../../scripts/eval/verify_ming_audio.py)

```sh
git clone https://github.com/inclusionAI/Ming-3.0-tts
git -C Ming-3.0-tts checkout c88c023ea6ccc08fd1e7a1d289cb6246c21deff1
python scripts/eval/verify_ming_audio.py --checkout ./Ming-3.0-tts --sources ./sources --fetch --output ./ming-results.json
```

## Canary-Qwen, Whisper Large v2 and StepAudio 3 Gen

Artificial Analysis tracks Canary-Qwen and Whisper Large v2 on its transcription board. Tocolo counts audio positions and the raw text of a supplied transcript for both checkpoints. The two text tokenizers each matched the 137 shared strings with the verified assets installed. [Artificial Analysis ASR comparison](https://artificialanalysis.ai/speech-to-text/non-streaming) · [Text comparisons](../evidence/featured-text-results.json)

| Identifier | Counting a ten-second clip | Validation |
| --- | --- | --- |
| `nvidia/canary-qwen-2.5b` | 125 positions inserted into the language model’s context | Matched the two NeMo 2.5 length functions on 70 input lengths. The tokenizer also matched the upstream SALM audio-locator behavior in five cases. |
| `openai/whisper-large-v2` | 1,500 encoder positions for one padded window | Matched the feature extractor and encoder convolution shapes on all 12 tested lengths. Supply each window individually when a caller segments long audio. |
| `stepaudio-3-gen-preview` | Estimated 125 temporal positions on audio input or output | StepFun publishes a 12.5 Hz representation with 16 codebook IDs per position. The library rounds a partial position up once per clip. Direct hosted token-count measurements are unavailable. |

For Canary, supply mono 16 kHz audio with at least 320 samples, which provides two complete mel frames for per-feature normalization. The referenced NeMo version drops an incomplete 160-sample hop and reduces each group of eight valid frames to one position. The SALM tokenizer registers `<|audioplaceholder|>` on the Qwen3-1.7B tokenizer. When counting a multimodal prompt manually, replace the locator with the audio contribution. [NVIDIA configuration](https://huggingface.co/nvidia/canary-qwen-2.5b/blob/b1469e1bba1cfe140205529c79c434ca47180960/config.json) · [NeMo SALM implementation](https://github.com/NVIDIA/NeMo/blob/ddcb2d6935045a556329f1afa653b8d918c36479/nemo/collections/speechlm2/models/salm.py) · [Canary length and locator measurements](../evidence/canary-results.json)

Whisper Large v2 accepts mono 16 kHz clips up to 30 seconds per window. For StepAudio, pass the original duration of one continuous input or generated clip. Trimming or stitching can change the output duration. The Gen estimate applies only to that documented preview ID. StepFun bills the route by input text characters. The separately ranked StepAudio 3 TTS and Realtime routes require their own evidence. [Whisper checkpoint](https://huggingface.co/openai/whisper-large-v2/tree/ae4642769ce2ad8fc292556ccea8e901f1530655) · [Whisper measurements](../evidence/whisper-results.json) · [StepFun Gen model guide](https://platform.stepfun.ai/docs/en/guides/models/stepaudio-3-gen) · [StepAudio 3 Gen technical report](https://arxiv.org/html/2609.12945v1)

Build the release library, set `TOCOLO_LIBRARY`, and provision the two published text tokenizers with `scripts/fetch_tokenizer.py`. The audio methods work without tokenizer assets. The following verification commands use PyTorch and Transformers 5.26.0. After the first download, omit `--fetch` for offline replay.

```sh
python scripts/eval/verify_canary.py --cache ./tokenizers --sources ./sources/canary --fetch --output ./canary-results.json
python scripts/eval/verify_whisper.py --sources ./sources/whisper --fetch --output ./whisper-results.json
```
