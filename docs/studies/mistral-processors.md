# Counting Mistral checkpoint and hosted inputs

## Voxtral speech synthesis

Artificial Analysis tracks the March 2026 Voxtral TTS model and October's Voxtral TTS 3 separately. Tocolo supports the March checkpoint `mistralai/Voxtral-4B-TTS-2603` and the dated API ID `voxtral-mini-tts-2603`. Use the checkpoint ID for reproducible local results. The hosted ID returns an estimate using the corresponding checkpoint. The October model's codec and prompt format still lack equivalent public verification. [Artificial Analysis speech leaderboard](https://artificialanalysis.ai/text-to-speech/leaderboard/provider-voice) · [Mistral model catalog](https://docs.mistral.ai/models) · [Published checkpoint and terms](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603/tree/b81be46c3777f88621676791b512bb01dc1cb970)

```sh
python3 scripts/fetch_tokenizer.py mistralai/Voxtral-4B-TTS-2603 --cache ./tokenizers
```

```python
from tocolo import Counter

with Counter("mistralai/Voxtral-4B-TTS-2603", cache="./tokenizers") as model:
    assert model.speech_request("Hello", "neutral_female")["tokens"] == 224
    assert model.speech_request("Hello", "ar_male")["tokens"] == 73
    assert model.audio(240_000, 24_000, "input")["tokens"] == 127
    assert model.audio(240_000, 24_000, "output")["tokens"] == 125
```

`speech_request` counts the ordinary text, the selected voice's placeholders and the five request markers. Each preset has its own length. All 20 presets matched the upstream encoder on the same 142 distinct strings, including the shared text suites, for 2,840 distinct request shapes. The checkpoint's tokenizer is a separate download under CC BY-NC 4.0. The Rust, Python and Node packages ship under MIT and contain no Voxtral tokenizer files. [SDK comparison and voice examples](../evidence/mistral-processor-results.json) · [Pinned tokenizer](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603/blob/b81be46c3777f88621676791b512bb01dc1cb970/tekken.json)

For reference audio, `audio(..., "input")` takes mono PCM sample frames after resampling to 24 kHz. It counts the SDK's entire reference segment, including its leading marker and end allowance. We compared the encoded sequence at 26 lengths around the 1,920-sample frame boundaries. A custom-reference request adds the ordinary text count and four more markers to that segment. For generated speech, `audio(..., "output")` estimates semantic frames from the waveform duration at 12.5 Hz, rounded up once per clip. The acoustic components within a frame share one decoder position. Output counts concern model context. Mistral prices this hosted synthesis model by input characters. [Mistral architecture](https://mistral.ai/news/voxtral-tts/) · [Artificial Analysis pricing and model comparison](https://artificialanalysis.ai/text-to-speech/leaderboard/provider-voice)

## Mistral chat and vision

The default single-user request from mistral-common adds three control positions to ordinary text on Ministral 3, Mistral Large 3, Magistral Small 2509 and Voxtral Small 2507. Mistral Large 4, Medium 3.5 and Small 4 add 15 positions including the serialized default model settings. Use `user_message` for exactly one text-only user message with default settings. For 12 checkpoints covering 27 IDs, Rust matched the complete SDK encoding on 1,141 distinct strings per ID. The Ministral 3 Reasoning checkpoints have their own pins. Their tokenizer differs from the Instruct version. All used the same 31 common prompts, 56 tokenizer edge cases, 50 public diagnostics, all 1,000 literal special-token spellings from each vocabulary and six short examples, with duplicate strings counted once. Identifiers sharing a checkpoint share the same reference. Five hosted routes also matched all 50 independently measured raw-text diagnostics each. Those observations come from YFarmX’s public comparison. [Public diagnostic methodology](https://yfarmx.com/ai/models/methodology/) [Model-by-model measurements](../evidence/mistral-processor-results.json) · [Mistral SDK 1.13.1](https://pypi.org/project/mistral-common/1.13.1/)

The Hugging Face renderer can produce a different prompt even when both libraries load the same checkpoint. For a single user message containing `[INST]`, the [NeMo template](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/blob/04d8a90549d23fc6bd7f642064003592df51e9b3/tokenizer_config.json) takes 4 tokens. [Devstral Small 2](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512/blob/d9ff3a2e073c5593f4d4fef4513eb067e862839f/chat_template.jinja) inserts a default system message and takes 393. The SDK takes 7 for either model. The checkpoint IDs `mistralai/Mistral-Nemo-Instruct-2407` and `mistralai/Devstral-Small-2-24B-Instruct-2512` target the Hugging Face template for a single string. The [Devstral processor](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512/blob/d9ff3a2e073c5593f4d4fef4513eb067e862839f/processor_config.json) reserves `[IMG]` for an image. Use `text` to count that literal as raw text.

Devstral Small 2 uses Mistral's [documented 262,144-token window](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512/blob/d9ff3a2e073c5593f4d4fef4513eb067e862839f/README.md) for budgeting. Its [configuration](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512/blob/d9ff3a2e073c5593f4d4fef4513eb067e862839f/config.json) allows 393,216 positions internally.

The OpenRouter ID `mistralai/mistral-large-4-0` selects a different, measured single-user frame. In 42 distinct archived prompts served by Mistral, the service recorded 28 tokens beyond raw text, 13 above the local SDK default. The held-out 13 prompts all reproduced that observed difference. This ID returns estimate quality for the recorded route. Other deployments and reasoning options can use different settings. [Replay](../evidence/mistral-processor-results.json) · [Training and holdout totals](../evidence/trace-results.json) · [Archived benchmark run](https://github.com/tokenwaster/llm-testing-public/tree/0edab2520244ef34e1572959d0b3c1be335a46a4/runs/2026-10-10_090304)

The 11 image-capable checkpoints covering 24 IDs use 28-pixel merged patches after rescaling to at most 1,540 pixels on the longest side. Each patch row adds one marker, so orientation can affect the count. The default processor produces 432 positions for 640 × 480 and 437 for 480 × 640. All 15 tested shapes matched the actual encoded token sequence for each checkpoint, including single-pixel images, extreme aspect ratios and rounding boundaries. The package needs only width and height. The hosted model IDs enforce the documented 10,000-pixel input limit per side. Explicit detail levels are unsupported. [Processor measurements](../evidence/mistral-processor-results.json) · [Mistral vision documentation](https://docs.mistral.ai/inference/conversations/vision)

## Reproduce

Build the Rust release library and point `TOCOLO_LIBRARY` at its absolute path. Install mistral-common 1.13.1 with its image and audio dependencies, NumPy, Pillow, OpenCV and SoundFile in the verification environment. Provision the checkpoints listed in the JSON report with `scripts/fetch_tokenizer.py`. The first replay with `--fetch` also downloads the checksum-pinned historical request logs and public diagnostic fixtures. Subsequent replays can run offline from both caches.

```sh
python scripts/eval/verify_mistral_processors.py --cache ./tokenizers \
  --diagnostics ./public-diagnostics --traces ./archived-traces --fetch --output ./mistral-processor-results.json
```
