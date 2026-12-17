# Estimating attachments from metadata

The [private Rust prototype](../lab/media.rs) adds images, audio and
video to a raw text estimate. If a caller already knows pixel dimensions,
sample counts or duration, the calculation takes a few nanoseconds and
requires no media decoding. Keep file inspection outside this estimate.
A base64 payload passed as text would answer a different question.

## What we tested

| Evidence | Matches | What it establishes |
| --- | ---: | --- |
| Gemma 4 image processor | 72 / 72 | 18 sizes at four detail levels |
| Llama 4 image processor | 20 / 20 | Automatic tiling, including extreme aspect ratios |
| Gemma 4 audio processors | 185 / 185 | Valid lengths across three variants. Another 10 correctly rejected inputs exceeded the 12B window |
| GPT-6 Astra documented examples | 3 / 3 | Published high-detail calculations |
| Gemini 3 Flash Preview recorded media | 13 / 13 | Five image, four audio and four video events using six distinct assets |
| Historical Gemini 2.5 Flash Developer API audio | 4 / 4 | Two short clips, with repeated recordings |
| Same legacy audio rule on Vertex AI | 0 / 2 | Both reported 100 tokens for a clip estimated at 119 |

These are archive and offline checks. The Gemini 3
[recorded requests](https://github.com/pydantic/pydantic-ai/tree/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_multimodal_tool_returns)
reuse two images, two audio files and two videos. Their modality counts
exclude the surrounding chat messages and tools. Related recordings
informed the pinned Tocolo rules, so this small sample is a regression
check. It cannot establish general accuracy on other clips or endpoints.

For the 10-second 320 × 176 video, the estimate was 660 visual tokens
plus 250 audio tokens. The archived request reported 910. The silent
1.305-second 1280 × 720 clip used one visual frame for 66 tokens. The
lab requires an explicit soundtrack flag and assumes one visual sample
per whole second with a minimum of one for a nonempty clip. Different
frame rates, clipping, endpoint routing and audio encoders can change
the result. Check the [Gemini media
budgets](https://ai.google.dev/gemini-api/docs/media-resolution) and
[video guide](https://ai.google.dev/gemini-api/docs/video-understanding)
when choosing a profile.

We separately compared 118,135 combinations of metadata with the pinned
Tocolo implementation. All 117,165 accepted estimates agreed and both
implementations rejected 970 cases. This checks formula consistency.
Those synthetic cases contribute no additional provider observations.

## Why the text and media results are separate

We paired 8,192 multilingual, dialogue, math and Rust texts with Gemma 4
and Llama 4 image processor outputs. These constructed pairs have separate
reference counts for text and images. V2 Balanced had **4.44%** weighted
error on text. The image formula matched every processor count. The
combined weighted error fell to **0.68%** because most positions came from
images. Using only the combined number would hide the text misses.

| Warm operation | Time per call | CPU J per million |
| --- | ---: | ---: |
| One image across supported profiles | 10.3 ns | 0.065 |
| Audio sample count and rate | 5.1 ns | 0.043 |
| Video dimensions, duration and soundtrack flag | 6.9 ns | 0.052 |
| V2 Balanced text on the paired inputs | 143.9 ns | 1.085 |
| V2 Balanced text plus one paired image | 150.9 ns | 1.148 |

All metadata were already parsed. This uses the same [Apple silicon
meter](energy.md) and three-process protocol as the [text panel](panel.md).
See [the full evidence](media-lab.json) for timing variation and formula
comparisons. Network access, decoding, extraction and model resolution
are outside the timed loop.

## The two-mode preview

We repeated the image comparison with the [newer Rust core](preview.md)
and added a second validation with 8,192 text and audio pairs. Each
audio input uses a Gemma 4 tokenizer count and one of the 185 valid
Gemma 4 processor outputs. We sample existing texts without replacement
within each panel and reuse processor cases. These are constructed
workloads. No additional provider calls were made.

| Method | Text in image pairs | Text + image | Text in audio pairs | Text + audio |
| --- | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | 30.48% | 4.67% | 32.82% | 9.91% |
| V2 Balanced | 4.44% | 0.68% | 4.61% | 1.39% |
| Original Fast | 3.07% | 0.47% | 3.01% | 0.91% |
| Original Balanced | 2.70% | 0.41% | 2.62% | 0.79% |
| Revised Fast | 2.93% | 0.45% | 2.90% | 0.88% |
| Revised Balanced | 2.53% | 0.39% | 2.50% | 0.76% |
| Candidate Fast | 2.88% | 0.44% | 2.84% | 0.86% |
| Candidate Balanced | 2.49% | 0.38% | 2.45% | 0.74% |

All rows use the same media count. The first row illustrates how
even a large text error can disappear into an image-heavy total. The
absolute number of missed tokens stays exactly the same when we include
the attachments. These figures pool all cases in each panel.

In all three versions, both modes reproduced the processor and documented examples
above through the CLI, including rejections. We also tested a request
combining two images, a video with sound and additional audio, then
checked that a silent track contributes no audio tokens. That test uses
the Gemini 3.5 Flash formula. Only the earlier Gemini 3 Flash Preview
recordings above supply video usage evidence. The [runner](../lab/preview_media.py)
verifies the Rust and CLI counts and saves separate reports for the
[original](preview-media.json), [revised](revised-media.json) and
[candidate](candidate-media.json) previews.

## Supported inputs

The exact model ID selects a media rule separately from the text tokenizer.
GPT-5.4 and GPT-5.5 share a text encoding and have different default image
budgets. The lab rejects unknown IDs, unsupported media and invalid sizes.
It reports an estimated input contribution. It excludes message framing,
tools, output tokens and billing adjustments. Some open processors count
placeholder positions. Provider image rules can include a multiplier.
Keep these units distinct when reconciling usage.

- GPT-5.4, GPT-5.5 and GPT-6 Astra use model-specific
  [patch budgets](https://developers.openai.com/api/docs/guides/images-vision?api-mode=chat).
- Claude Sonnet 4.6 uses the standard tier. Opus 4.7 and Sonnet 5.5
  use the high tier. The implementation fits a
  [28-pixel grid](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates).
- Gemini 3 Flash Preview, 3.5 Flash, 4 Argon and 4 Hydrogen accept images,
  audio and video. The historical 2.5 Flash profile accepts images and
  audio using the Developer API convention. Use the actual serving model.
- Gemma 4 31B, E2B, E4B and 12B accept images. The three smaller profiles
  also support 16 kHz audio. E2B and E4B report clipping over 30 seconds.
  The 12B rule requires one window of at most 30 seconds.
- Llama 4 Scout and Qwen 3.5 9B or 4 35B accept automatic image detail.
  Llama uses four possible landscape grids for oversized images. After
  orienting the longer edge horizontally, a grid with more than four rows
  can fit at most three columns and is dominated by a 4 × 4 canvas.

## Try it locally

From a prepared lab checkout, pass UTF-8 text on standard input and a
JSON array of attachment descriptions. The order is width, height, detail
for images. Audio uses sample frames per channel and sample rate in hertz.
Video adds milliseconds and a required boolean for the soundtrack.

```sh
printf 'Describe this.' | python3 lab/media_benchmark.py count \
  --model gpt-5.5 --parts '[["image",1024,1024,"high"]]'

printf 'Compare the clips.' | python3 lab/media_benchmark.py count \
  --model gemini-3.5-flash \
  --parts '[["video",320,176,"auto",10000,true],["audio",48000,16000]]'
```

The helper uses the current Rust V2 Balanced text route. It leaves the
published interfaces unchanged. See [reproduction instructions](../lab/README.md#media-metadata).
