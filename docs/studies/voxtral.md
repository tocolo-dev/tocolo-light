# Voxtral speech input

Artificial Analysis lists Voxtral Small Transcribe 3 and Voxtral Mini Transcribe 3 on its non-streaming speech recognition leaderboard. Both were released on October 20, 2026. Lexcount estimates how many audio positions a clip occupies in the decoder’s context. Mistral prices transcription by duration. [Artificial Analysis speech recognition](https://artificialanalysis.ai/speech-to-text/non-streaming) · [Mistral’s model release](https://docs.mistral.ai/resources/release-note/2026-10-20-voxtral-3-audio-family-release)

| Model selection | 1 second | 10 seconds | 30 seconds | 30 seconds + one 16 kHz sample | Counting basis |
| --- | ---: | ---: | ---: | ---: | --- |
| Voxtral Mini or Small Transcribe 3 | 13 | 125 | 375 | 376 | Estimated audio positions |
| Voxtral Small 24B 2507 | 375 | 375 | 375 | 750 | Published processor’s padded audio positions |

The two Transcribe 3 models use audio embeddings at 12.5 positions per second. Lexcount rounds once at the end of the clip. Mistral publishes the rate. The hosted padding policy and integer rounding are unverified. Request markers, language hints, vocabulary hints, timestamps and the generated transcript have separate costs. For the six IDs across Mini and Small, the text counter uses the published Ministral 3B and Mistral Small 4 family tokenizers. Each agreed with Mistral’s Tekken SDK on 137/137 shared raw text prompts. The route labels remain estimates. [Mistral architecture](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/) · [Model aliases](https://docs.mistral.ai/studio/audio/migrate-from-voxtral-2) · [Text comparisons](../evidence/featured-text-results.json)

For the older 2507 checkpoint, Mistral’s encoder pads each 16 kHz mono clip in 30-second increments. Lexcount counts the audio placeholders and excludes the opening audio marker. We ran the SDK with the published tokenizer configuration over 20 waveform lengths, including one sample either side of each 30-, 60- and 90-second boundary. All three IDs matched on all 20 lengths. Scaleway independently documents 375 positions for 13 seconds and 2,250 for 178 seconds. [Pinned Mistral configuration](https://huggingface.co/mistralai/Voxtral-Small-24B-2507/blob/da5b42409f279fdd92febee0511a6c32828569c1/tekken.json) · [SDK comparison](../evidence/voxtral-audio-results.json) · [Scaleway accounting examples](https://github.com/scaleway/docs-content/blob/main/pages/generative-apis/faq.mdx)

```python
from lexcount import Counter

with Counter("voxtral-small-transcribe-3-0") as model:
    count = model.audio(160_000, 16_000, "input")
    assert count["tokens"] == 125 and count["quality"] == "estimate"

with Counter("mistralai/Voxtral-Small-24B-2507") as model:
    assert model.audio(160_000, 16_000, "input")["tokens"] == 375
```

All nine transcription and understanding identifiers listed here appear in the catalog with the direction and unit. The Transcribe 3 rules cover file transcription. Realtime 3 and TTS 3 use different processing paths. Voxtral TTS 2603 has its own speech synthesis, reference-audio and output-frame methods. [Speech synthesis measurements](mistral-processors.md#voxtral-speech-synthesis) [Audio inventory](../models.md#audio)

To replay the 2507 check, install mistral-common 1.13.1 with its soundfile audio dependency and NumPy, build the release library and set `LEXCOUNT_LIBRARY` to its absolute path. Once the pinned tokenizer is installed, the comparison runs offline.

```sh
python scripts/fetch_tokenizer.py mistralai/Voxtral-Small-24B-2507 --cache ./tokenizers
python scripts/eval/verify_voxtral_audio.py --cache ./tokenizers --output ./voxtral-audio-results.json
```
