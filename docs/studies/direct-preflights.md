# From a local token count to a provider input total

A tokenizer can match its reference on every string in a test and still miss a request by hundreds of tokens. A provider may insert tool definitions, citation instructions or a rendered page. An API may also include work done after submission in its usage record. Check the native request's `quality`, `method` and warnings before using a raw text guarantee to set a context budget.

These measurements use synthetic requests on December 13, 2026. The [direct checks](../live-verification.md#direct-provider-checks) reproduce the contrasts with small generated inputs. Provider behavior can change. Local regression tests run without credentials.

## What a preflight can establish

In the first pass we paired eleven [Claude](https://platform.claude.com/docs/en/build-with-claude/token-counting) and [Gemini](https://ai.google.dev/api/tokens) count requests with short generations. The model and input stayed fixed. The generation calls added output limits. Counts below are **input** tokens.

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

Across both passes, 18 of 34 Gemini pairs differed between operations. The sample includes 19 Flash and 15 Hydrogen pairs selected to stress tools, schemas and attachments. All 25 Claude pairs agreed between operations. Five usable GPT-6.1 Terra pairs also agreed, including three PDFs, one bitmap and a text control. One more Terra generation had no usable receipt and is excluded. These small, deliberately difficult samples cannot establish a general disagreement rate.

| Additional input | Local at measurement | Count endpoint | Generation input | Generation minus count |
| --- | ---: | ---: | ---: | ---: |
| Gemini 3.8 Flash, one-second WAV and prompt | 29 | 37 | 30 | −7 |
| Gemini 3.8 Flash, high-detail PDF | 1,070 | 1,125 | 1,069 | −56 |
| Gemini 4 Hydrogen, output schema | 18 | 144 | 225 | +81 |
| Gemini 4 Hydrogen, Korean schema prompt | 21 | 159 | 201 | +42 |
| GPT-6.1 Terra, bitmap | 22 | 21 | 21 | 0 |
| GPT-6.1 Terra, scanned PDF | 1,488 | 1,488 | 1,488 | 0 |

The WAV contributed 32 audio tokens in the count and 25 in generation. Both operations added five text tokens. On Hydrogen, the difference between Google’s totals explains only part of Tocolo’s miss. Prefer the reported generation input for evaluating context budgets. Compare billing separately, including cached tokens and [work performed after submission](openai-requests.md#separating-input-from-hosted-work). Other [Responses PDF layouts](#openai-responses-pdfs) below were checked only against the count endpoint.

Changes of provider, gateway or [header](claude-tool-history.md#request-headers) can also change the effective prompt. Treat those as separate routes. A local miss when both operations agree, such as the 14 versus 42 tool example above, remains a Tocolo error.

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

## Gemini Developer preflight experiment

We tested how closely a local estimate could predict `countTokens` for `gemini-3.8-flash` on the Developer API. Tocolo still returns its SDK-oriented estimate. **The experimental adjustments below are outside the library.**

We used 56 synthetic requests to explore the rules. Counting one extra token per content turn, no extra system frame and no charge for the tested response schemas explained the text results. For function declarations and replies, we counted a structured representation inspired by the [Gemma 4 template](https://huggingface.co/google/gemma-4-E4B-it/blob/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/chat_template.jinja). For media we kept the image grid and used the [nominal 560 tokens per default PDF page](https://ai.google.dev/gemini-api/docs/document-processing#tokens-and-billing). The experiment matched 55 totals. It missed a one-second WAV by seven tokens.

We froze those rules and saved predictions for 16 independently written requests about a fictional sound museum before submitting them. The cases used English and Korean, one to five turns, and the default media resolution. All 16 requests returned counts. Each error column sums absolute differences in input tokens.

| Input | Cases | Provider total | Library error | Experimental error |
| --- | ---: | ---: | ---: | ---: |
| Text, system and history | 6 | 274 | 16 | 0 |
| Typed and JSON response schemas | 2 | 81 | 11 | 0 |
| Function declarations and a prior result | 4 | 490 | 286 | 0 |
| PDFs, an image and mixed attachments | 4 | 5,099 | 202 | 0 |

The new requests tested one service, one model alias and one date. No generation accompanied this second set. The [paired PDF example](#what-a-preflight-can-establish) shows why the same 560-token rule can overstate generation usage. The experiment provides no calibration for Vertex AI, Interactions, cached content, large histories or managed tools.

## Claude documents

[Enabling citations](https://platform.claude.com/docs/en/build-with-claude/citations#token-costs) changed the request by 515 tokens in both Sonnet 4.6 examples. It added an estimated 483 tokens once and 16 per chunk for the two chunks in each file. Changing the number of documents, pages and boundaries separated these effects.

- The [document rules](../../src/request/anthropic/documents.rs) apply a versioned envelope, optional title and context, then a text or page charge. The first cited document carries the instruction cost. A marker before it excludes that cost.
- Ordinary text and extracted PDF text use approximate Unicode sentence boundaries. A custom block stays one chunk. Text-only custom chunks on the older profiles use interior tokenization to avoid repeating the start-of-prompt adjustment. The host can split sentences differently.
- To isolate citations on **past answers**, 32 additional controls on Haiku 4.5 and Sonnet 5.5 changed only the references or source length. A first reference on a text block added 17 or 19 tokens. Subsequent referenced blocks added roughly 16 or 18. Two references on one block cost four more than one. Lengthening the quoted excerpt did not change the increment.
- The native estimate uses 16 or 18 per referenced answer block, plus four per additional character or custom block location after an enabled document. The measurements cover one and two locations. The rule extends to larger lists and retains supported locations if others are unknown. It does not count quoted text again. Other shapes trigger `anthropic_citation_history_not_fully_counted`. These rules estimate the frame without validating the document offsets.

[Document tests](../../tests/request_media/documents.rs) check the frame, prefix and total. [Tool tests](../../tests/claude_parallel_results.rs) exercise call order, disjoint IDs and argument counts. See [Claude Messages](claude-messages.md) for the limits of text extraction.

## OpenAI Responses PDFs

[File detail](https://developers.openai.com/api/docs/guides/file-inputs#pdf-detail-levels) and the endpoint matter. In a GPT-5 mini request a single US Letter scan contributed 954 estimated tokens at low detail and 2,876 at high. Replacing the page with selectable text can remove most of that visual cost.

For [measured Responses profiles](../../src/request/openai/pdf.rs), the estimate adds a file frame, extracted text, 13 tokens per page with text and a separate allowance for recognized scans. With no selectable text, the empty-text adjustment occurs once per file. A text layer on a scan and the same text on another page produced the same increment. In aligned text, two or three ASCII spaces behaved like one. Wider gaps retained a separate token in the tested examples.

The parser checks page geometry and drawing instructions without rendering or decompressing image data. It uses a fallback on uncertain layouts. Chat, standalone PDFs and unmeasured models keep the separate page allowance. OCR, fonts, vector graphics, unusual page transforms and service changes can all move the result. See [the archived comparison](openai-requests.md#pdf-uncertainty) for the errors that remain.

### Figures on a page

An image can fill only part of a PDF page. In a high-detail GPT-6.3 Astra preflight a 360-point square at the corner counted as 859 tokens. Centering it on the same page cost 922. The difference is consistent with padding that stops at the page edges. With a different image, moving the caption from just above the picture to the top of the sheet changed the input from 507 to 1,602 tokens.

The [layout reader](../../src/media/pdf/layout.rs) estimates the bounds of a single axis-aligned bitmap or a simple diagram made from filled rectangles and straight strokes. It adds about ten points on each side, clips the result to the visible page and applies the file's detail grid. It can also include the extent of one short ASCII label. Glyph widths, ascenders and stroke widths are approximations. Complex transforms, multiple images and ambiguous figures can still fall back to the fixed allowance. A page on that fallback can contribute text to the document.

The first implementation used 24 placement and drawing controls. We then froze predictions for ten new A4 files on each of GPT-5 mini and GPT-6.1 Terra. Fourteen of 20 preflights matched. The same caption placement missed by 45 tokens on both models. Four drawings with just one rectangle and one stroke fell back to a page allowance and missed by 1,080 each. Treating that simple mark as decoration brought the replay to 18 of 20 matches. The caption misses remain.

A final [`pdf-layout` suite](../../scripts/verification/direct_inputs.py) used a third page size and GPT-5.5. The six predictions below were recorded before contacting the Responses count endpoint. They all matched. These are small synthetic controls, and generation usage was not checked.

| Input | PDF detail | Local total | Preflight |
| --- | --- | ---: | ---: |
| Figure alone | High | 355 | 355 |
| Caption near the figure | High | 373 | 373 |
| Same caption farther away | High | 699 | 699 |
| One rectangle and a line | High | 35 | 35 |
| Two rectangles and a line | High | 883 | 883 |
| Same diagram | Low | 30 | 30 |

To review the request hashes and predicted counts offline, run the [direct plan](../live-verification.md#direct-provider-checks) with `--models gpt-5.5 --suite pdf-layout`. The [generator](../../scripts/verification/direct_inputs.py) contains the fixed contents.
