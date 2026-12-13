# Claude client tool history and completed thinking

This study extends the [Messages estimates](claude-messages.md). The historical comparison uses recorded public input usage, including cache reads and writes. Separate [preflight tests](direct-preflights.md) vary the input without generating a reply. The model's internal formatting is private. The estimates apply only to the profiles and message shapes below.

## A call followed by a text result

Compare two consecutive requests with the same instructions, definitions, settings and message prefix, ignoring streaming mode. Verify that the added assistant message reproduces the preceding response, reconstructing streamed events when needed. Subtract the two reported input counts to isolate the new call and result. Compare the generated output count separately to estimate how much of the increase belongs to the assistant.

Count the visible assistant and result text, tool name, argument keys and decoded string values once. For `n` top-level arguments, add these estimated framing tokens.

| Model | Assistant call | Result | Combined |
| --- | ---: | ---: | ---: |
| Haiku, Sonnet and Opus 4.5, Sonnet and Opus 4.6 | 34 + 15n | 11 | 45 + 15n |
| Opus 4.7 | 23 + 19n | 29 | 52 + 19n |
| Opus 4.8, Sonnet and Opus 5, Haiku, Sonnet and Opus 5.5 | 23 + 19n | 5 | 28 + 19n |

Each side includes its existing three-token message frame. The split estimates the prefix through a marked call. Actual cache hits depend on provider state. In [two Haiku calls](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_following_a_skill_anthropic_claude-haiku-4-5_loads_a_skill_and_its_reference_file_and_follows_them.yml), the function and first argument recur with one key added. After subtracting visible tokens, the output overhead grows from 49 to 64, and combined overhead grows from 59 to 76. All 11 Sonnet 5.5 increments matched both columns. Sonnet 5 has just four one-key examples. Its split is less certain.

The [implementation](../../src/request/anthropic/history.rs) requires an adjacent single call and nonempty response with matching IDs and a declared name. Extra text after a single text result is charged separately. Appending it leaves an earlier marked call prefix unchanged. The 41 paired text requests cover nine empty objects, 23 one-key and nine two-key objects. Two more [Sonnet 5.5 calls](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/harness/planning/cassettes/test_planning/TestEndToEnd.test_tool_loop_reads_the_previous_request_from_cache_on_the_wire%5Banthropic%5D.yaml) support integer arguments on that profile. Separate serial and parallel probes on Haiku 4.5 and Sonnet 5.5 kept the increment per argument through 12 top-level keys. This extends the earlier two-key comparison on related models. The estimator counts parameter values inside an invocation, avoiding spurious prompt-start tokens on numbers and Korean text. Nested JSON gets spaced separators. Larger objects use the same increment per field. Unmatched IDs and non-object inputs keep the serialized estimate for a single call.

## A tool returning one attachment

The original recordings covered single attachments. The adapter now counts the call, reply and media separately. A result can contain several inline images, PDFs, text documents and captions. Adding an argument or caption keeps the call frame. The native media estimate requires a successful result, automatic selection and no examples, parallel restriction, thinking, effort, context controls or output schema. Canonical conversion flattens text documents and loses some of these settings. Use the original Messages payload when available.

With PDF spacing held fixed, this change reduced summed absolute error from 1,932 to 1,774 tokens across 13 requests in eight files. All seven image, three PDF and three text document requests improved. Ten Sonnet 5.5 requests, including [six file formats](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_file_format_support/test_probe%5Banthropic-tool_return%5D.yaml), gained eight tool tokens each. Three Haiku 4.5 requests, including [a returned PDF](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_multimodal_tool_attachments_anthropic_claude-haiku-4-5_reads_pdfs_returned_from_tools.yml), gained 26 each. Excluding the three requests that shared files with earlier first-turn controls gives 1,834 to 1,700. Sonnet 4.5 and Sonnet 5 share their family's measured text frames without a direct attachment comparison; unmeasured profiles outside the table keep the generic attachment estimate.

Outside those 13 requests, two Sonnet 4.5 Bedrock Invoke recordings replayed as Messages reduced the shortfall from 47 to 21 tokens for [an image](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_multimodal_tool_attachments_bedrock_claude-sonnet-4-5_describes_images_returned_from_tools.yml) and 44 to 18 for [a PDF](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_multimodal_tool_attachments_bedrock_claude-sonnet-4-5_reads_pdfs_returned_from_tools.yml), both repeating the Haiku tasks.

Two of the 13 direct requests used citations. The nine cited requests in the wider comparison lacked an otherwise identical request with citations disabled. The [separate document study](direct-preflights.md#claude-documents) measures this effect.

## Parallel calls

A single assistant message can request several tools. Eight recorded assistant responses with the same prefix as the subsequent input support an estimate of 20 tokens per call, plus 19 per argument and the tokens in names, keys and decoded string values. That is the call portion of the Sonnet 5 frame with one shared message boundary. Measurements covered two through four calls and up to 12 arguments per call. Larger batches use the same rule. Each call needs a distinct nonblank ID, a declared name and an argument object. The original Messages payload must use automatic selection and contain only optional leading text followed by the calls. Thinking controls, context controls, disabled parallelism and input examples disqualify this case.

In the original assistant-only comparison, summed absolute error for the assistant output fell from 374 to 9 tokens across the eight responses. On those same exchanges, error for **growth in the next input** fell from 940 to 563. That comparison counted the result text and omitted extra wrappers. The six primary comparisons cover five distinct tool lists. Two additional cases share files with earlier controls. These small samples informed the rule.

On a complete native batch the adapter now matches each reply by ID, even after reordering. Each call and reply includes the name once. Older 4.5 and 4.6 profiles add 25 once and 17 per result, with a four-token reduction per argument across each complete pair. If that exceeds the 17-token reply frame, the remainder reduces the call. All sections remain nonnegative. Opus 4.7 uses 27 once and 22 per result. The other measured profiles use three once and 22 per result.

Missing IDs, duplicate replies, errors, nontext results and partial batches skip the matched reply rule. [Tests](../../tests/claude_parallel_results.rs) check both the combined total and prefix behavior.

The estimate for the assistant message is independent of which result arrives first. A cache marker on the first call includes only that call. Canonical conversion drops tool choice and can merge multiple results under one ID. Use the original Messages body for forced tool selection or when measuring a cacheable prefix.

## Thinking

Following Anthropic's [context rules](https://platform.claude.com/docs/en/build-with-claude/context-windows) and [extended thinking guidance](https://platform.claude.com/docs/en/build-with-claude/extended-thinking), Tocolo omits prior thinking and redacted thinking on Sonnet 4, Opus 4.1, Haiku 4.5 and Sonnet 4.5 when a completed text answer is followed by a fresh user turn. That turn may include several text parts, an image or a document. For serial tool loops, a completed answer also closes preceding single calls paired by ID with one text result each. This extension follows the documented lifecycle and has synthetic regression cases. We have no matching measurement for that full sequence. Active, mismatched and mixed-result loops retain their reasoning. Prior thinking stays in context from Opus 4.5 and Sonnet 4.6 onward. Conversion to the canonical request joins multiple thinking blocks in its single reasoning field. The native path keeps their boundaries. When trimming preserves the first assistant message, its next neighbor can change whether that reasoning is in context. Dropping another message can therefore increase the total. The trim search groups candidates by the next message and whether the tool loop is complete.

Some later models replay hidden reasoning through opaque signatures or return only a summary of it. In eight Sonnet 5 histories the prior response's reported thinking usage explained all but 48 of 3,802 missing tokens. In six Sonnet 5.5 cases the gap matched reported thinking minus the visible summary. In other recordings, a setting that discards a mismatched block left totals within one token without this adjustment. A signature alone supplies neither the earlier usage nor the retention decision. Avoid counting its encoded length as ordinary text.

The existing 29-token manual-thinking estimate also applies once to two Haiku and Sonnet 4.5 cases. One is plain alternating text dialogue with completed reasoning, including [redacted blocks](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_anthropic/test_anthropic_model_thinking_part_redacted.yaml). The other is a [single user text turn with client tools](https://github.com/simonw/llm-anthropic/blob/30d4d939c4b48b45115c2c1a95332d1d0688277c/tests/cassettes/test_anthropic/test_fixed_version_tool_chain_with_thinking_display_regression.yaml), automatic selection and no tool examples or parallel restrictions. Both require enabled thinking with at least 1,024 budgeted tokens, no system prompt, cache marker, output format, effort or task budget. Output budgets never count as input.

### Request headers

On eligible manual-thinking requests with tools, changing the `anthropic-beta` header alone affected the count. For local counting pass `"betas": ["interleaved-thinking-2025-05-14"]` alongside the Messages fields when the original request used it. This list is local metadata. In direct HTTP requests the flag goes in the header. The interleaved adjustment is separate from the manual-thinking estimate.

| Model in paired controls | Header off | Header on | Increment |
| --- | ---: | ---: | ---: |
| Haiku 4.5, Opus 4.5 | 597 | 745 | 148 |
| Sonnet 4.6 | 597 | 615 | 18 |
| Opus 4.6 | 597 | 597 | 0 |

Sonnet 4.5 uses the same estimate as Haiku 4.5. Other beta settings can trigger `anthropic_beta_configuration_not_counted`. The [direct suite](../live-verification.md#direct-provider-checks) includes controls with the flag present and manual thinking off.

## Structured output

For the standard `json_schema` wrapper containing only `type` and `schema`, serialize the inner object schema as indented UTF-8 JSON with two spaces per level. Add 81 estimated instruction tokens on Haiku, Sonnet and Opus 4.5 and on Sonnet and Opus 4.6. Add 120 on Opus 5, Opus 5.5 and Sonnet 5.5. These values estimate [private instructions](https://platform.claude.com/docs/en/build-with-claude/structured-outputs#prompt-modification-and-token-costs). They can vary by template and field order.

The [renderer](../../src/request/anthropic/framing.rs) uses the same schema estimate in native and canonical requests, including the legacy `output_format` location. It retains the compact wrapper plus 140 for other profiles, extra wrapper fields, schemas without `type: object`, and trees exceeding 32 levels or 4,096 values. These local limits bound indentation growth. Bare schemas keep the existing warning about uncounted instructions.

For a single uncached user text turn with the measured object schema, the 4.5 and 4.6 profiles can also include the 29-token manual-thinking estimate. The budget and effort checks still apply. System prompts, tools and tool choices exclude this adjustment. The [single independent manual example](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_anthropic/test_anthropic_output_tool_with_thinking.yaml) went from eight high to one low. The canonical form omits the thinking settings. Use native Messages for that estimate and cache markers.

The analysis excluded ReqLLM and earlier first-turn control files before comparing renderings. Among 22 ordinary 4.5 and 4.6 schema requests, subtracting the indented schema from the inferred format cost left 79–82 tokens across ten schemas. Compact outer JSON left 113–156. Eight ordinary 5.x requests from one project left 117–120 across four schemas. A separate Opus 5 count-only comparison [without](https://github.com/simonw/llm-anthropic/blob/30d4d939c4b48b45115c2c1a95332d1d0688277c/tests/cassettes/test_anthropic/test_async_count_tokens.yaml) and [with a format](https://github.com/simonw/llm-anthropic/blob/30d4d939c4b48b45115c2c1a95332d1d0688277c/tests/cassettes/test_anthropic/test_anthropic_count_command.yaml) rose by 208, including 88 tokens of indented schema.

Against the revised tool history estimate, the schema change reduced summed absolute error from 553 to 66 on 55 nonparallel Messages requests outside the reserved files. One [parallel call](https://github.com/pydantic/pydantic-ai/blob/93406bbfbc651682f646f9eda4818216b43b5381/tests/models/anthropic/cassettes/test_output/test_mixed_tools_native_output.yaml) illustrates how errors can cancel. The first request improved from 13 tokens high to one low. Before adjusting parallel calls, its follow-up went from 95 low to 109 low. The assistant correction now puts the follow-up 61 low. The recorded input grew by 160 tokens and the estimate grew by 100.

## Offline comparisons

The following figures describe the earlier comparison. Replaying the 659 direct requests with the later document and tool estimates lowered absolute error from 19,861 to 10,386 tokens. Fifty requests improved and three worsened. Matches rose from 344 to 362 and totals within one from 465 to 494. The largest unresolved class includes prior reasoning the client cannot recover from an opaque signature.

The table gives **sums of absolute errors in tokens** against the earlier implementation at `b0eecee`. Groups overlap. The 21 development increments and 20 additional increments share no source files, parsed requests, initial tasks, tool lists or final call signatures. The 41 increments span 36 files and 22 final call signatures. Four additional increments share files with earlier first-turn controls but use different interactions. The remaining 16 include [n8n](https://github.com/n8n-io/n8n/blob/35d1c49731eb2f5cba84ca72cdb9266f4d5c64f7/packages/%40n8n/agents/src/__tests__/integration/cassettes/structured-output/returns-structuredoutput-after-resume-generate.json) and [Pydantic AI](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/anthropic/cassettes/test_output/test_strict_false_tool_native_output.yaml). All ReqLLM cases and earlier first-turn controls were reserved for evaluation.

| Comparison | Before | After |
| --- | ---: | ---: |
| 21 development increments | 683 | 13 |
| 20 additional increments | 671 | 8 |
| 16 additional increments excluding shared files | 563 | 8 |
| 46 full requests with matching tool histories | 1,770 | 58 |
| 5 completed manual-thinking histories | 12,223 | 2 |
| 3 initial tool requests with manual thinking | 90 | 3 |
| 79 direct requests with structured output, including parallel calls | 1,478 | 315 |
| 12 parallel call histories, including three outside the rule | 1,411 | 1,028 |
| 659 direct Messages requests with attributable usage | 36,496 | 19,861 |
| 34 earlier first-turn tool controls | 36 | 36 |
| 90 [ReqLLM Messages](../live-verification.md#replay-a-larger-public-sample) | 2,388 | 2,110 |

Of those 659 requests, 155 improved and one worsened. Exact agreement rose from 307 to 344. Two redacted histories account for 12,110 tokens of the reduction. The cited PDF that worsened remains 1,565 tokens low. The samples are retrospective and repeated patterns limit generalization. [Regression tests](../../tests/claude_tool_chains.rs) check accounting, cache boundaries, profiles and trimming locally.
