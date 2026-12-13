# Counting Claude Messages locally

Use `Counter::user_message`, Python’s `user_message`, or Node’s `userMessage` to estimate the input for **one nonempty user string**. The package includes the Claude vocabularies. No asset download is required. The counter applies each model’s whitespace and message framing rules. Custom system instructions, tools, previous turns, cache accounting and output tokens require different accounting. [Supported identifiers](../models.md#single-user-prompts)

```python
from tocolo import Counter

with Counter("claude-fable-5-2") as model:
    text = "Explain the concept of recursion with a simple example."
    assert model.text(text)["tokens"] == 16
    assert model.user_message(text)["tokens"] == 24
```

| Observed framing | Supported Claude IDs |
| ---: | --- |
| 7 tokens | Haiku 4.5, Opus 4.5, Opus 4.6, Sonnet 4.5 and Sonnet 4.6. The three 4.5 snapshot IDs returned by the gateway are supported. |
| 11 tokens | Opus 4.7 |
| 6 tokens | Opus 4.8, Sonnet 5, Fable 5 and Opus 5 |
| 8 tokens | Fable 5.1, Fable 5.2, Opus 5.5, Sonnet 5.5 and Haiku 5.5 |

## Full request estimates

Use `anthropic_messages_detailed` with the original [Messages](https://platform.claude.com/docs/en/api/messages) payload. Its `total` estimates the input for the whole request. A standalone image count covers only visual patches. A standalone text count omits message framing. Don't add either to the returned total.

```python
from tocolo import Counter

with Counter("claude-sonnet-5-5") as counter:
    request = {
        "system": "Be concise.",
        "messages": [{"role": "user", "content": "한국어로 답해 주세요."}],
    }
    usage = counter.anthropic_messages_detailed(request)
    assert usage["quality"] == "estimate"
    assert usage["total"] == sum(usage["breakdown"].values())
    print(usage["total"], usage.get("warnings", []))
```

## What changes the estimate

For completed tool calls, interrupted reasoning and schema rendering, see the [controlled comparisons](claude-tool-history.md).

- **Text and turns.** For one plain text-only user message on a supported profile, Tocolo joins consecutive text parts without a separator. Splitting a Korean syllable or moving a newline across a block boundary can change the result of counting each part separately. Use the top-level `system` field. The Messages adapter rejects a `system` role inside `messages`. Simple system prompts and user–assistant–user exchanges have their own measured framing on [selected profiles](../../src/request/anthropic/framing.rs).
- **Tools.** Tocolo adds the tool prompt once. It uses the [published token counts](https://platform.claude.com/docs/en/about-claude/pricing#tool-use) where available. Otherwise it estimates the size and reports `anthropic_tool_prompt_unpublished`. Definition costs use the name, description, a spaced serialization of the schema and estimated delimiters. The cost of selecting a tool enters the prefix after the system blocks. The adapter rejects server tools, MCP and `defer_loading: true`. A [deferred schema](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool) may never enter the context.
- **Thinking.** On Claude 4.5 and 4.6, Tocolo adds an estimated 29 input tokens for manual thinking with a budget of at least 1,024. The simplest case is one uncached user string or text block without `effort` or `task_budget`. Two matched pairs gave the same increase on [Sonnet](https://github.com/simonw/llm-anthropic/blob/30d4d939c4b48b45115c2c1a95332d1d0688277c/tests/cassettes/test_anthropic/test_thinking_prompt.yaml) and [Haiku](https://github.com/crmne/ruby_llm/blob/6626b07b928cf993e1409f1d559f545810f14fd5/spec/fixtures/vcr_cassettes/chat_count_tokens_with_anthropic_claude-haiku-4-5_counts_requests_with_thinking_enabled.yml). Some plain object schemas, automatic tool requests and completed text histories have [additional evidence](claude-tool-history.md#thinking). Adaptive thinking and system prompts stay outside this adjustment. Tocolo never adds the requested output budget to the input count.
- **Structured output.** For the [measured profiles and schema shapes](claude-tool-history.md#structured-output), Tocolo counts the indented object schema and adds 81 or 120 estimated instruction tokens once. Other supported wrappers retain the compact object plus 140 estimate. The [provider describes the extra prompt](https://platform.claude.com/docs/en/build-with-claude/structured-outputs#prompt-modification-and-token-costs). Its wording and size can change. Other format shapes retain an omission warning.
- **Caching and history.** `cached_input_tokens` identifies an eligible prefix, including a possible zero. [Actual cache reads and writes](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) depend on prior calls. For a [stored thread](https://platform.claude.com/docs/en/build-with-claude/message-threads), supply the complete local history without the continuation reference. An ID alone cannot recover prior context.

## Images and PDFs

A plain user turn with one inline image adds three estimated framing tokens, whether or not it includes text. Multiple images, documents, tools, output schemas, history and system prompts fall outside this adjustment. Text split into multiple caption blocks retains the same image framing. This last property is a local consistency rule.

[Visual tokens](https://platform.claude.com/docs/en/build-with-claude/vision) are computed from resized dimensions. For example, 1920 × 1080 uses 1,560 patches on Sonnet 4.6 and 2,691 on Sonnet 5.5. [PDF pages](https://platform.claude.com/docs/en/build-with-claude/pdf-support) always use the standard tier. Tocolo estimates a grid from the visible page dimensions, with a maximum of 1,568 tokens per page. A US Letter page gives 1,530 and a square page gives 1,521. Missing or unusable geometry falls back to 1,568. The local text extractor does no OCR.

The native adapter estimates the document wrapper and, on [measured profiles](../../src/request/anthropic/documents.rs), the instruction and chunk costs of [citations](https://platform.claude.com/docs/en/build-with-claude/citations#token-costs). Check for `anthropic_citation_overhead_estimated` or `anthropic_citation_overhead_not_counted`. A cited prior reply has an additional history warning. Use [the paired inputs](direct-preflights.md#claude-documents) to distinguish a citation miss from a text extraction miss.

### Why the components matter

In an earlier run, one [Sonnet 5.5 PDF](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_anthropic/test_document_binary_content_input.yaml) was 31 tokens low. With citations, comparable recordings on [Sonnet 4.5](https://github.com/pydantic/pydantic-ai/blob/97b06fff7f8d8355671da38d378fd472755c756a/tests/models/cassettes/test_citations/test_document_citations%5Banthropic-pdf%5D.yaml) and [Sonnet 5.5](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_citations/test_document_citations%5Banthropic-pdf%5D.yaml) were 525 and 854 tokens low. Use reported usage for billing and leave headroom when checking long or citation-heavy inputs.

A spacing correction in the local PDF extractor improved four uncited requests for the same file. The local text count fell from 1,328 to 1,097, within one token of an independent extraction with pypdf. On a cited request for the same file, the shortfall grew from 1,334 to 1,565. The old spacing happened to offset some missing citation overhead. This is why the regression tests check the text and framing contributions separately.

On the same nine cited requests, the December 13 estimate brought total absolute error from 7,721 to 29 tokens. Five matched exactly and seven were within one. Repeated documents limit how far these results transfer. The [separate preflight panel](direct-preflights.md#a-fresh-panel-of-complex-requests) exposed a different issue with citations in prior assistant messages.

## Evidence and limits

The December 12, 2026 review compared selected public recordings with local counts before and after the framing changes. Some examples informed development, and some groups overlap. Repeated formats and prompts reduce the number of independent tests. These samples cannot predict the error rate for an application.

| Recorded requests | What was compared | Before | After |
| --- | --- | ---: | ---: |
| 90 [ReqLLM Messages](../live-verification.md#replay-a-larger-public-sample) | Mean absolute error, tokens | 49.26 | 26.53 |
| 71 comparable Claude 5.x requests from [Cloudflare](https://github.com/cloudflare/cloudflare-docs/tree/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models) and two Pydantic AI revisions ([first](https://github.com/pydantic/pydantic-ai/tree/11efbf606e9767bda88e12c261997327b75e80f5/tests/models/cassettes/test_anthropic), [second](https://github.com/pydantic/pydantic-ai/tree/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models)) | Matched totals | 28 | 53 |
| 34 additional [Claude 5.x client-tool requests](https://github.com/pydantic/pydantic-ai/tree/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests) held back from fitting | Matched totals | 0 | 27 |
| 29 no-tool schema requests including [n8n](https://github.com/n8n-io/n8n/tree/35d1c49731eb2f5cba84ca72cdb9266f4d5c64f7/packages/%40n8n/agents/src/__tests__/integration/cassettes/structured-output) | Mean absolute error, tokens | 143.66 | 10.76 |
| 17 plain single-image requests including [ellmer](https://github.com/tidyverse/ellmer/blob/8689612cf21940055122fc4c2202aec6169f5f0a/tests/testthat/_vcr/anthropic-images.yml) and [Braintrust](https://github.com/braintrustdata/braintrust-sdk-python/blob/dc5be6b8e58fcf52e0907af1864ed7658ebdf9e4/py/src/braintrust/integrations/anthropic/cassettes/0.48.0/test_anthropic_messages_create_with_image_attachment_input.yaml) | Matched totals | 0 | 16 |

All eight held-back single-image requests matched. None of the 29 schema requests matched exactly in that earlier run. See the [updated comparison](claude-tool-history.md#offline-comparisons) for current schema estimates. One of the 34 tool requests worsened by ten tokens. Multi-turn tool use, citation-enabled documents, task budgets and thinking history remain particularly uncertain. Rejections earn no accuracy credit.

[Run the processor comparisons](../../verification/README.md#multimodal-processor-comparisons) to check both image tiers, PDF accounting and mixed Messages locally. The [larger replay](../live-verification.md#replay-a-larger-public-sample) separately tests the 90 ReqLLM inputs against recorded usage.

## Measured complete requests

We compared the public package method to recorded request totals without subtracting a frame. Cloudflare’s catalog includes 38 qualifying receipts across 15 provider aliases. All 38 matched. Nine of those receipts also identify one of three dated snapshots. Each snapshot produced the same result as its alias. For streams the scorer reads the input count from the initial message event and checks for a complete stream. Some requests specify thinking or output options. Agreement on those examples leaves other option combinations unverified. [Recorded requests](https://github.com/cloudflare/cloudflare-docs/tree/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models) · [Counts and response IDs](../evidence/claude-message-results.json)

Fable 5.2 reported 24 on the recursion question, compared with 19 on Opus 4.5, 27 on Opus 4.7 and 22 on Opus 4.8. The public Fable 5.2 and Fable 5.1 receipts also agree on two requests outside the single-user method, one with a system instruction (40) and one with previous turns (105). Haiku 5.5 reported 40, 38 and 23 on a classification request, an extraction request and a checklist request respectively. These observations test the family mapping on a small set of inputs. The inferred vocabularies still carry estimate quality. [Fable 5.2 receipts](https://github.com/cloudflare/cloudflare-docs/blob/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models/anthropic-claude-fable-5.2.json) · [Haiku 5.5 receipts](https://github.com/cloudflare/cloudflare-docs/blob/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models/anthropic-claude-haiku-5.5.json)

| Corpus | Coverage | Complete totals matched |
| --- | --- | ---: |
| Token Count Compare | The same 31 prompts on seven Claude IDs | 217/217 in 1.29.0, up from 215/217. Both corrected counts were on Opus 4.6. |
| Rosetta Code holdout and MultiPL-E | 272 shared code inputs each on Opus 4.5, Opus 4.7 and Opus 5 | 816/816 |
| tokwc development fixtures | Boundary and Unicode cases on eight modern Claude IDs | 3,024/3,024 |

Development fixtures test implementation agreement. The other corpora test performance on independently recorded inputs or material held out by the vocabulary researchers. The resulting sample sizes describe the available evidence for each model. [Token Count Compare](https://github.com/williamliu-ai/token-count-compare/tree/c66f57da4ba4f9980d3002a30a448fa6fac8e143) · [ctok holdout counts](https://github.com/sanderland/ctok/tree/07b303129759284e2cc13369453b69aeb569a278/tests/fixtures) · [tokwc fixtures](https://docs.rs/crate/tokwc/0.1.0/source/tests/fixtures/claude_api.jsonl)

Build the release library and set `TOCOLO_LIBRARY` to its absolute path. Provide both Git checkouts and the `claude_api.jsonl` file from tokwc 0.1.0. The replay checks the pinned Git objects and the SHA-256 of each downloaded source. It can run offline once the catalog files are present.

```sh
python3 scripts/eval/score_claude_messages.py --compare ./token-count-compare --ctok ./ctok \
  --tokwc ./tokwc-0.1.0/tests/fixtures/claude_api.jsonl --sources ./sources --fetch --output claude.json
```
