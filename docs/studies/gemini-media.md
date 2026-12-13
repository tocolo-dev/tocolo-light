# Estimating Gemini media inputs

Use `gemini_request_detailed` for an original `generateContent` body. Check the media fields in `breakdown` and read `warnings` before using the total for a context budget. Accessing `image`, `pdf_bytes`, `audio_bytes` or `video` directly gives a component of that budget. All the generation rules below are estimates. [Gemini Embedding 2](../multimodal.md#embedding-processors) has its own processor and limits.

## Resolution and dimensions

The [Google resolution table](https://ai.google.dev/gemini-api/docs/media-resolution) gives the following budgets for Gemini 3 and 4. For a given [model identifier](../models.md), check the `vision` entry in the [registry](../../data/models.json) for `gemini_resolution`. Some of the listed models share a rule by family, with no recording of their own.

| Detail | Image | PDF page | Visual sample | Audio tokens per second |
| --- | ---: | ---: | ---: | ---: |
| Auto | 1,120 | 560 | 70 | 25 |
| Low | 280 | 280 + text | 70 | 25 |
| Medium | 560 | 560 + text | 70 | 25 |
| High | 1,120 | 1,120 + text | 280 | 25 |
| Original | 2,240 | Unsupported | Unsupported | Unsupported |

A 1,280 × 800 image at medium resolution gives **522 tokens**. The estimate fits a grid with 29 columns and 18 rows to a budget of 560. In general, round each side down separately. The following expression describes the calculation for positive width `w`, height `h` and budget `b`.

```text
columns = floor(sqrt(b × w / h))
rows    = floor(sqrt(b × h / w))
tokens  = columns × rows
```

This grid is an inference from recorded usage. A square image at the default setting gives 33 × 33 = 1,089 tokens. If either dimension would yield zero cells, Tocolo falls back to the full budget. The [independent checks](../../scripts/verification/resolution.py) search the possible cell counts using integer comparisons.

Image-generation models differ. For [Gemini 3 Pro Image](https://ai.google.dev/gemini-api/docs/models/gemini-3-pro-image) Tocolo uses 560 tokens per input image. For [3.1 Flash Image](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-image) and [3.1 Flash Lite Image](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite-image) two default-resolution recordings support using the full 1,120. Other detail levels on these last two models extrapolate from the table.

### Legacy PDF estimates

The `gemini25` rule budgets 258 tokens per page. Detailed request counts flag that fixed allowance. For the same one-page file, archived Gemini 2.5 Flash responses attributed [258 tokens on the Developer API](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_pdf_models_gemini_gemini-2_5-flash_understands_pdfs.yml) and [1,290 on Vertex AI](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_pdf_models_vertexai_gemini-2_5-flash_understands_pdfs.yml) to the document. Vertex reported [516 for two copies](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_pdf_models_vertexai_gemini-2_5-flash_handles_multiple_pdfs.yml) and [258 alongside a PNG](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_pdf_models_vertexai_gemini-2_5-flash_can_handle_array_of_mixed_files_with_auto-detection.yml). The prompts also differed. A single multiplier would miss that variation.

For current requests, check the returned `modelVersion`. Google [documents automatic routing](https://ai.google.dev/gemini-api/docs/deprecations) on the Developer API from `gemini-2.5-flash` to `gemini-3.5-flash-lite` and from `gemini-2.5-pro` to `gemini-3.8-flash` starting December 1, 2026. Tocolo preserves the historical profiles for replay. Select the actual serving model explicitly when it differs.

## Build a request

```python
from base64 import b64encode
from pathlib import Path
from tocolo import Counter

image = b64encode(Path("tests/fixtures/square.png").read_bytes()).decode("ascii")
body = {
    "generationConfig": {"mediaResolution": "MEDIA_RESOLUTION_LOW"},
    "contents": [{"role": "user", "parts": [
        {"text": "Which shape is this?"},
        {"inlineData": {"mimeType": "image/png", "data": image},
         "mediaResolution": {"level": "MEDIA_RESOLUTION_MEDIUM"}},
    ]}],
}
with Counter("gemini-4-argon") as model:
    result = model.gemini_request_detailed(body)
    assert result["breakdown"]["images"] == 529
    print(result["total"], result.get("warnings", []))
```

- A part overrides `generationConfig.mediaResolution`. An unspecified part inherits the request setting. Per-image `MEDIA_RESOLUTION_ULTRA_HIGH` corresponds to `original`. Custom token budgets have no local rule.
- `inlineData` also works inside `functionResponse.parts`. The decoder accepts standard or URL-safe Base64 with or without padding, as specified by [ProtoJSON](https://protobuf.dev/programming-guides/json/#representation-of-each-type). It never fetches `fileData` URIs.
- **PDFs.** Estimate the grid from the page's visible area, intersecting its inherited `MediaBox` and any `CropBox`. Use the full allowance for missing or unusable geometry. An explicit low, medium or high resolution also adds locally extracted text. The default skips text extraction. When the resolution matters, use the native request adapter. Converting a PDF with explicit resolution to the canonical format returns an error. Local extraction cannot reproduce hosted layout analysis or OCR.
- **Video.** Provide `videoMetadata.endOffset` and optionally `startOffset` and `fps`. Tocolo subtracts [duration offsets](https://protobuf.dev/reference/protobuf/google.protobuf/#duration) before sampling. It estimates whole visual samples at one FPS by default, with at least one sample for any positive interval. An empty interval gives zero. The native adapter preserves nanoseconds. Canonical conversion rounds the interval up to milliseconds, which can add a sample at a boundary. Use `video` with independently known dimensions for grid sizing. The adapter uses the full visual budget per sample, without opening a video container, counting a soundtrack or predicting dynamic reads. See [Google's video guidance](https://ai.google.dev/gemini-api/docs/video-understanding).
- **Audio.** Round up once after multiplying the duration by 25. The generation adapter also accepts `audio/aiff` for uncompressed AIFF and `audio/ogg` for single-stream Vorbis. Opus in Ogg remains supported. These probes validate the sample clock without decoding audio. They do not verify every packet or checksum. For a supported MP3 with a consistent Lavc gapless tag, Tocolo excludes encoder delay and padding. For other containers, a caller with decoded sample count and sample rate can use `audio` directly.

The native adapter rejects explicit `documentMetadata`, `spreadsheetMetadata` and `audioMetadata`. It cannot apply page selection, spreadsheet ranges or audio clipping locally. For video, you can request frames alone or the default frames and audio. The estimate counts frames. An audio-only selection is unsupported.

## Comparison with recorded usage

We inspected [RubyLLM recordings](https://github.com/crmne/ruby_llm/tree/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes) and complete, hash-verified files from a partial [Pydantic AI archive](https://github.com/pydantic/pydantic-ai/tree/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests). The review found 294 successful events with attributable input media usage, 189 distinct parsed requests and 42 distinct files. The table covers the comparable media components of Gemini 3 Flash Preview, 3.8 Flash, 4 Argon and 4 Hydrogen. It includes 116 generation and 118 Interactions records. Interactions supplied component evidence only.

| Supplied to Tocolo | Recorded totals matched | Sum of absolute errors in tokens |
| --- | ---: | ---: |
| Image bytes | 85 / 85 | 0 |
| PDF bytes | 15 / 19 | 2,284 |
| Supported audio bytes | 55 / 56 | 1 |
| Video duration and dimensions from an independent reader | 72 / 74 | 7 |
| Total | 227 / 234 | 2,292 |

On the 218 components supported in both versions, `b0eecee` matched none and had 114,361 tokens of absolute error. The current estimator matched 211. The extra 16 matches reuse two clips, one AIFF and one Ogg Vorbis. The table excludes eight AAC and eight MP4 audio inputs that still require an independent duration. These data informed the estimates.

The image requests reuse 13 files at five sizes. The PDFs reuse two single-page files. All four PDF misses were tool results consistent with the higher page budget. Default video examples span only about 1.31 to 1.34 seconds. The frame rule on long clips remains uncertain. Applying the higher budget to every tool PDF would worsen agreement from 9 of 13 to 4 of 13. The advantage on generation requests alone disappears when each endpoint and file combination gets equal weight. Selecting explicit high resolution can add extracted text as well.

A separate adapter check passed each of the 164 original parsed generation requests to the library. It accepted 115, up from 26. Of the remaining 49, 41 lacked timing and eight used unsupported audio. All 115 estimates agreed with the corresponding standalone methods and 103 matched the recorded media usage. Those denominators include other model families and overlap the table above.

### Transcription

The [3.5 Transcribe model page](https://docs.cloud.google.com/gemini/platform/models/gemini/3-5-transcribe) lists the preview and general-availability IDs for synchronous and live transcription. Tocolo estimates [25 input tokens per second](https://ai.google.dev/gemini-api/docs/pricing) for each. The two synchronous preview recordings reported 217 and 93 audio tokens, matching the duration estimates. They also reported 9 and 4 text tokens without visible text. `gemini_audio_transcription_config_not_counted` flags unmodeled transcription settings. The live preview rate is a family estimate. Catalog inclusion does not imply current availability.

## Why a total can still differ

A December 13 [paired comparison](direct-preflights.md#what-a-preflight-can-establish) on Gemini 3.8 Flash showed a 40-token difference for one PDF on the same service. The Developer API's preflight reported a 560-token document. Generation usage reported a 520-token image. The local grid gave 520, with a separate one-token shortfall in text. Preserve the endpoint, modality breakdown and returned model when investigating a discrepancy.

A thought signature can accompany an otherwise ordinary text part or tool call. The warning `gemini_thought_signature_context_not_counted` means the counter cannot reconstruct any retained context encoded by the service. Tocolo still counts visible content.

Two services can return different [prompt usage](https://ai.google.dev/api/generate-content#UsageMetadata) for the same request. For example, the recorded [Developer API](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_with_schema_with_gemini_gemini-3-flash-preview_accepts_a_json_schema_and_returns_structured_output.yml) reports 13 tokens and [Vertex AI](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_with_schema_with_vertexai_gemini-3-flash-preview_accepts_a_json_schema_and_returns_structured_output.yml) reports 77 for the same 318-byte JSON body.

There is also [a later Developer API recording](https://github.com/googleapis/dotnet-genai/blob/094719bdd1022db156a2a8c3316d102ebbf91be3/Google.GenAI.E2E.Tests/Recordings/GenerateContentToolsTest.GenerateContentSchemaPropertyOrderingResponseJsonSchemaGeminiTest.json) paired with [a Vertex AI recording](https://github.com/googleapis/dotnet-genai/blob/094719bdd1022db156a2a8c3316d102ebbf91be3/Google.GenAI.E2E.Tests/Recordings/GenerateContentToolsTest.GenerateContentSchemaPropertyOrderingResponseJsonSchemaVertexTest.json) for Gemini 3.5 Flash. With the same system message, user text and response schema, usage was 48 and 181 respectively. The local SDK-style estimate is 56. The recordings are about an hour apart. Neither a fixed offset nor a service-specific rule follows from one such pair.

In RubyLLM’s [June](https://github.com/crmne/ruby_llm/tree/12779995f42b8c368583a3ce77231d243f321767/spec/fixtures/vcr_cassettes), [August](https://github.com/crmne/ruby_llm/tree/3abe4e58f04650a3b6b565b191ac5b7ace269fce/spec/fixtures/vcr_cassettes), [October](https://github.com/crmne/ruby_llm/tree/41c3e8e7ad3512d00d47c163c81a86dfb119c5a2/spec/fixtures/vcr_cassettes) and [November](https://github.com/crmne/ruby_llm/tree/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes) recordings, both services repeated their own count in 56 of 57 comparable groups. Each group had the same recorded body, operation, API versions per service and requested and returned model across dates. We paired calls within ten minutes and required a repeat at least a week later on each service. We kept normal stops with reconciled usage and no reported cache or separate tool prompt tokens. Repeated prompts give evidence about stability, with limited coverage of new inputs.

Google’s [migration guide](https://docs.cloud.google.com/gemini/platform/models/migrate) explains that older infrastructure undercounted response schemas and function calls. The recordings do not identify the accounting system behind each response. These observations cannot establish a billing rule. [Hosted preflight counts](https://docs.cloud.google.com/gemini/platform/models/capabilities/get-token-count) can also differ from final usage. Preserve the endpoint and settings in any application-level calibration.
