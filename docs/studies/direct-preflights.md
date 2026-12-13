# From a local token count to a provider input total

A tokenizer can match its reference on every string in a test and still miss a request by hundreds of tokens. A provider may insert tool definitions, citation instructions or a rendered page. An API may also include work done after submission in its usage record. Check the native request's `quality`, `method` and warnings before using a raw text guarantee to set a context budget.

These measurements use synthetic requests on December 13, 2026. The [direct checks](../live-verification.md#direct-provider-checks) reproduce the contrasts with small generated inputs. Provider behavior can change. Local regression tests run without credentials.

## What a preflight can establish

We paired eleven [Claude](https://platform.claude.com/docs/en/build-with-claude/token-counting) and [Gemini](https://ai.google.dev/api/tokens) count requests with short generations. The model and input stayed fixed. The generation calls added output limits. Counts below are **input** tokens.

| Model and input | Local estimate | Count endpoint | Generation usage |
| --- | ---: | ---: | ---: |
| Sonnet 4.6, text document | 79 | 79 | 79 |
| Same document with citations | 594 | 594 | 594 |
| Sonnet 4.6, PDF | 1,655 | 1,655 | 1,655 |
| Same PDF with citations | 2,170 | 2,170 | 2,170 |
| Sonnet 4.6, serial client tools | 740 | 738 | 738 |
| Sonnet 4.6, parallel client tools | 757 | 756 | 756 |
| Sonnet 4.6, question alone | 18 | 18 | 18 |
| Gemini 3.8 Flash, question alone | 5 | 6 | 6 |
| Same question with a typed schema | 7 | 6 | 6 |
| Same question with a tool declaration | 14 | 42 | 42 |
| Same question with a one-page PDF | 525 | 566 | 526 |

In the last row Google's Developer API reported six text tokens both times. The attachment went from 560 `DOCUMENT` tokens to 520 `IMAGE` tokens. Adding 40 per page to match that preflight would make the generation estimate worse. The tool miss has a different cause to investigate. Both endpoints agreed on 42. See [the SDK and service comparison](gemini-media.md#why-a-total-can-still-differ).

The [OpenAI count endpoint](https://developers.openai.com/api/docs/guides/token-counting) supplied Responses preflights. We have no paired generation result for those inputs. Use reported usage for billing and keep [server-side work](openai-requests.md#separating-input-from-hosted-work) separate from initial input.

## A fresh panel of complex requests

After development we froze the build and 44 independently written requests about a print shop. The requests share source material. They include a transcript, a bitmap, selectable and scanned PDFs, mixed pages, tool declarations, prior calls and cited answers. None repeated a development request verbatim. Treat the results as a targeted test of these shapes. All have request quality `estimate`.

| Preflight | Cases | Exact matches | Within one | Within 0.2% | Absolute error | WAPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Sonnet 4.6 and Opus 5.5 | 20 | 5 | 11 | 13 | 106 | 0.46% |
| GPT-5 mini and GPT-6.3 Astra | 18 | 4 | 12 | 10 | 74 | 0.63% |
| Gemini 3.8 Flash | 6 | 0 | 2 | 1 | 259 | 6.67% |
| Total | 44 | 9 | 25 | 24 | 439 | 1.14% |

WAPE is the sum of absolute errors divided by the sum of reference counts. Only 40 requests were supported on `bb2cf39`. On those same 40 the absolute error fell from 6,247 to 436 tokens. The four newly accepted GPT-5 mini files contributed three more. The comparison includes one interrupted preflight recovered in a separate run. Each request has one successful observation.

Two Claude replies carried references to specific source blocks. The first pass missed 32 and 36 tokens. The [follow-up](#claude-documents) corrected both. That is a retrospective result. The table preserves the original scores. An earlier 56-request panel used to diagnose wide calls and mixed PDFs is excluded.

## Claude documents

[Enabling citations](https://platform.claude.com/docs/en/build-with-claude/citations#token-costs) changed the request by 515 tokens in both Sonnet 4.6 examples. It added an estimated 483 tokens once and 16 per chunk for the two chunks in each file. Changing the number of documents, pages and boundaries separated these effects.

- The [document rules](../../src/request/anthropic/documents.rs) apply a versioned envelope, optional title and context, then a text or page charge. The first cited document carries the instruction cost. A marker before it excludes that cost.
- Ordinary text and extracted PDF text use approximate Unicode sentence boundaries. A custom block stays one chunk. Text-only custom chunks on the older profiles use interior tokenization to avoid repeating the start-of-prompt adjustment. The host can split sentences differently.
- To isolate citations on **past answers**, 32 additional controls on Haiku 4.5 and Sonnet 5.5 changed only the references or source length. A first reference on a text block added 17 or 19 tokens. Subsequent referenced blocks added roughly 16 or 18. Two references on one block cost four more than one. Lengthening the quoted excerpt did not change the increment.
- The native estimate uses 16 or 18 per referenced answer block, plus four for a second location. It covers one or two character or custom block locations after an enabled document. It does not count quoted text again. Other shapes trigger `anthropic_citation_history_not_fully_counted`. These rules estimate the frame without validating the document offsets.

[Document tests](../../tests/request_media/documents.rs) check the frame, prefix and total. [Tool tests](../../tests/claude_parallel_results.rs) exercise call order, disjoint IDs and argument counts. See [Claude Messages](claude-messages.md) for the limits of text extraction.

## OpenAI Responses PDFs

[File detail](https://developers.openai.com/api/docs/guides/file-inputs#pdf-detail-levels) and the endpoint matter. In a GPT-5 mini request a single US Letter scan contributed 954 estimated tokens at low detail and 2,876 at high. Replacing the page with selectable text can remove most of that visual cost.

For [measured Responses profiles](../../src/request/openai/pdf.rs), the estimate adds a file frame, extracted text, 13 tokens per page with text and a separate allowance for recognized scans. With no selectable text, the empty-text adjustment occurs once per file. A text layer on a scan and the same text on another page produced the same increment. In aligned text, two or three ASCII spaces behaved like one. Wider gaps retained a separate token in the tested examples.

The parser checks page geometry and drawing instructions without rendering or decompressing image data. It uses a fallback on uncertain layouts. Chat, standalone PDFs and unmeasured models keep the separate page allowance. OCR, fonts, vector graphics, unusual page transforms and service changes can all move the result. See [the archived comparison](openai-requests.md#pdf-uncertainty) for the errors that remain.
