# Audio and text counts from public recordings

Version 1.13.0 adds local audio estimates to 28 identifiers. Twelve are Qwen routes, including the Audio 3.0 Realtime and Omni 3.5 Realtime models on the Artificial Analysis speech leaderboard. Sixteen are Gemini Developer API audio-understanding models, including Gemini 4 Argon, Carbon, Hydrogen and Neon. That release covered audio for 52 identifiers. [Full inventory](../models.md#audio) · [Artificial Analysis speech-to-speech leaderboard](https://artificialanalysis.ai/speech-to-speech/) · [Qwen release dates](https://docs.qwencloud.com/changelog/models)

## Estimating a ten-second audio clip

| Model family | Input | Output |
| --- | ---: | ---: |
| Qwen Audio 3.0 / 3.1 Realtime Plus and Flash | 125 | 125 |
| Qwen3 Omni Flash and its dated realtime route | 125 | 125 |
| Qwen3.5 Omni Plus and Flash, including realtime | 70 | 125 |
| Qwen3.8 Omni Flash | 70 | Unsupported |
| Qwen3.8 Omni Flash Realtime | 70 | 125 |
| Gemini Developer API audio understanding | 320 | Unsupported |
| Gemini Live | 250 | 250 |

Qwen publishes the rates for input and output separately. Lexcount treats zero frames as an absent clip, applies a one-second minimum to a nonempty Qwen clip, and rounds the final fractional token up. The final integer rounding is a local convention. Accumulate frames over a clip before counting. Passing successive microphone packets individually can apply the minimum repeatedly. The Omni estimates cover ordinary mono processing. Qwen documents double input usage for opt-in spatial processing on the 3.8 realtime route. Speech history, corresponding text, tools and other session inputs can contribute additional usage. [Qwen Audio Realtime pricing](https://docs.qwencloud.com/developer-guides/getting-started/model-prices#realtime-voice-chat) · [Omni audio conversion](https://docs.qwencloud.com/developer-guides/speech/multimodal-speech) · [Omni Realtime conversion and history](https://docs.qwencloud.com/developer-guides/speech/realtime-multimodal-speech)

The shared regression suite passes the same 15 durations, from zero to 60 seconds, through the sample-frame and WAV-file entry points for all 92 identifiers. Across 122 supported model directions, both entry points returned the same number in 1,814 cases. Both rejected the 16 inputs outside their supported length ranges. These appear as null in the report. The comparisons exercise minimum durations, padding and subsecond rounding. Hosted measurements follow below. [Shared audio count vectors](../evidence/multimodal-recordings.json)

## One WAV through three APIs

The same 88,800-frame, 24 kHz mono recording appears in six archived requests. We decoded each attachment and extracted the provider’s audio-only usage field. A separate MP3 has 103,680 decoded frames at the same rate. For streaming WAV headers that leave both RIFF and data lengths unspecified, the native counter uses the complete frames present in the file. [Pinned RubyLLM recordings](https://github.com/crmne/ruby_llm/tree/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes) · [Individual measurements and clip hashes](../evidence/multimodal-recordings.json)

| Recording and route | Requests | Reported audio tokens | Gemini Developer API estimate |
| --- | ---: | ---: | ---: |
| 3.70 s WAV, Gemini 2.5 Flash, Gemini Developer API | 3 | 119 | 119 |
| 4.32 s MP3, Gemini 2.5 Flash, Gemini Developer API | 1 | 139 | 139 |
| Same WAV, Gemini 2.5 Flash, Vertex AI | 2 | 100 | 119 |
| Same WAV, Gemini Decision 1, Decisions API | 1 | 113 | 119 |

Google documents 32 tokens per second for audio understanding and mono mixing for multichannel files. Four developer-API requests matched the estimate across two distinct inputs. Gemini 4 uses the published rate. This replay contains no Gemini 4 recording with an isolated audio usage count. The Vertex and Decisions rows show why a caller needs to select the API as well as the model. Neither route has a fitted audio rule here. [Google audio understanding](https://ai.google.dev/gemini-api/docs/audio) · [Gemini Decision 1](https://ai.google.dev/gemini-api/docs/models/gemini-decision-1)

## The same user text across APIs

Six archived token-count calls recorded the identical question “What is the capital of France?” All six local raw tokenizers returned seven. The services reported the following input counts for the complete single-user request. [Request and response measurements](../evidence/multimodal-recordings.json)

| Publicly recorded route | Reported input tokens |
| --- | ---: |
| Gemini 2.5 Flash, Vertex AI | 7 |
| Gemini 3.5 Flash, Gemini Developer API | 8 |
| GPT-5.6 Luna, Responses API | 13 |
| Claude Haiku 4.5, Anthropic Messages | 14 |
| GLM-5.3 Flash, Hetzner Messages | 19 |
| Kimi K3, Moonshot | 92 |

A separate set of generation recordings supplies three shared prompts on five routes. We used the capital question as the control and compared the changes in input usage on the other two questions. The model-specific local counters reproduced all 10 differences. The generic o200k_base baseline reproduced seven. This small test covers short English questions. The control offsets stay out of the runtime. [Full measurements](../evidence/multimodal-recordings.json) · [Larger shared text evaluation](proxy-coverage.md)

## Reproduce locally

Install FFmpeg and the Python evaluation dependencies PyYAML, tiktoken, tokenizers and botocore. Build the release library and point `LEXCOUNT_LIBRARY` at it. Provision the external tokenizers for the models in the table with the repository installer. The script reads a pinned public Git revision. A complete local clone can replay it offline.

```sh
git clone https://github.com/crmne/ruby_llm ruby_llm
python scripts/eval/score_multimodal_recordings.py --repo ruby_llm --cache ./tokenizers --output ./multimodal-recordings.json
```
