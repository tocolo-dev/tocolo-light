# Direct OpenAI request estimates

Use a direct model ID and the original Chat or Responses payload. The [adapter](../../src/request/openai/direct.rs) estimates a common message frame for GPT-5 and GPT-6 models using ordinary or measured o200k. It excludes Codex and healthcare variants. Gateway names, dated aliases and supplied prior counts retain their separate paths. The direct o3 estimate is limited to plain single-user Responses input.

Message framing, client functions, output format and attachments contribute independently. A custom setting still triggers the template-options warning. Only a subset of these combinations has been measured. Use reported generation input usage to evaluate the estimate for your application.

## Where a token goes

The ordinary Chat estimate adds three tokens to start a reply and four per message. In the supported recordings, two tokens start the reply. Each user or system message adds four, as does a separate instructions field. An assistant text message adds six. The change saves one token on a user turn and adds one on a user–assistant–user history. Adjacent text parts in one message may form a single token across the join. Distinct messages stay separate. The [direct Astra and Sol recordings](../evidence/dubias-route-results.json) independently give ten framing tokens on all 23 usable instructions-plus-user requests with low reasoning effort.

For [serial calls](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_function_calling_openai_gpt-5_6-luna_can_use_tools_in_multi-turn_conversations.yml), an ID links a call to its adjacent result. The estimate counts the arguments, the result and two copies of the qualified name such as `functions.ping`, plus 18 tokens on Responses or 17 on Chat. This includes both message frames. Changing only the ID leaves the total unchanged. The namespace and its overhead are shared across functions. The overhead is 9 tokens on Responses and 91 on Chat. Each simple function contributes its TypeScript declaration. A complex parameter schema uses its own general estimate. A missing declaration, ambiguous ID or parallel call keeps the serialized call estimate without affecting independent declarations. Inline media are counted separately wherever they occur in the conversation.

For a [strict output object](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_with_schema_with_openai_gpt-5_6-luna_accepts_a_json_schema_and_returns_structured_output.yml), add six tokens, the name and compact JSON containing the types, properties and any string enums. Each property must be required exactly once. The required list approximates property order when parsing sorted the keys. The 21 matching requests used only five distinct formats.

On `gpt-5.6-luna`, one non-strict function and a strict output object can share the initial message frame. Two RubyLLM recordings have instructions and a single user message. The [input-count endpoint](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/chat_count_tokens_with_openai_gpt-5_6-luna_counts_instructions_tools_and_structured_output.yml) returned 82 and a [different generation](https://github.com/crmne/ruby_llm/blob/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes/evaluation_uses_evaluator_tools_to_obtain_evidence_before_assessing_the_answer.yml) reported 144 input tokens. Adding the existing declaration costs to one frame matched both. These observations cover one SDK and one model. The same additive rule for other direct GPT-5 and GPT-6 models and longer histories is an extrapolation.

A bare [computer declaration](https://github.com/pydantic/pydantic-ai/tree/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/harness/computer_use/cassettes/test_openai_live) adds an estimated 811 tokens on `gpt-5.4-mini` and `gpt-5.5` with a single user string. All 13 examples set reasoning context to `all_turns`. The estimate also accepts an omitted setting. A single future compaction threshold does not supply any earlier context. The recordings included up to two client functions. Adding more functions or turns keeps the same computer charge. An extra built-in retains its own omission warning. A duplicate or configured computer declaration is outside the rule. Future actions and screenshots remain unknown.

## What changed with the family rule

In the 458 archived direct inputs without executable hosted tools described below, 95 estimates changed. Total absolute error fell from 4,084 to 3,859 tokens and exact matches increased from 269 to 287. Errors grew on 34 inputs. One Chat PDF overestimate grew by 86 tokens. The largest undercount went from 99 to 100. The number of undercounts of at least 50 tokens fell from eight to five. These are retrospective results on a fixed sample. The tables below describe earlier stages of the work.

## Offline replay

The development sample used 173 selected requests from [Pydantic AI](https://github.com/pydantic/pydantic-ai/tree/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests) and [RubyLLM](https://github.com/crmne/ruby_llm/tree/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes). They include 149 Responses, 20 Chat and four input-count requests, with 157 distinct normalized bodies. The Pydantic archive was partial. Only complete recordings with verified file hashes were used. The comparison starts at `b0eecee`. It covers selected text, tool and schema shapes, including some excluded from the final rule. It measures agreement on development data.

| Input | Requests | Matches before → after | Sum of absolute errors in tokens |
| --- | ---: | ---: | ---: |
| Text, instructions or history | 65 | 15 → 61 | 96 → 4 |
| Functions with or without history | 71 | 1 → 57 | 1,820 → 224 |
| Output format only | 22 | 0 → 21 | 687 → 7 |
| Functions and format together | 2 | 0 → 2 | 50 → 0 |
| Computer | 13 | 0 → 13 | 10,530 → 0 |
| Total | 173 | 16 → 154 | 13,183 → 235 |

In 21 request pairs, the second added a call and its result. Nineteen pairs kept the same settings. The incremental count matched on 15 pairs, up from zero. Six kept the older accounting because they used references or multiple tools with parallel calls disabled. Four changed Chat totals remained one token high and a Responses total was ten high.

On a separate [ReqLLM replay](https://github.com/agentjido/req_llm/tree/cfae953f36c471f39cd9aee1038d3dce086ae973/test/support/fixtures/openai), matches on 112 buffered direct Responses requests rose from 61 to 67. Another 38 streamed requests went from 15 to 23 matches. Fourteen pairs have the same request after removing streaming options. These panels are not independent. The replay was reserved for evaluating these changes. Earlier single-user estimates used some of these recordings. These estimates can drift with the serving template. Use the recorded provider usage for billing.

An explicitly [strict function](https://developers.openai.com/api/docs/guides/function-calling#strict-mode) must require each property. Responses functions with a described but optional field under `strict: true` keep the general estimate. Tocolo does not validate the entire JSON Schema dialect.

### Separating input from hosted work

A broader replay included 805 recorded requests and 587 comparable totals. Of the 482 comparable direct requests, 165 moved closer to observed usage and none moved farther away. All 105 comparable gateway totals stayed unchanged. This wider replay includes development requests. We grouped the responses after inspecting them for hosted work.

| Direct requests | Cases | Matches before → after | Sum of absolute errors in tokens |
| --- | ---: | ---: | ---: |
| No executable hosted tool declared | 458 | 114 → 269 | 25,924 → 9,839 |
| Hosted tool available, no confirmed execution | 3 | 0 → 0 | 5,079 → 5,079 |
| Hosted work or continuation visible in response | 21 | 0 → 0 | 247,425 → 247,425 |
| All comparable direct requests | 482 | 114 → 269 | 278,428 → 262,343 |

The final row includes outputs with evidence of search, code execution or other hosted work. Those recordings do not isolate the initial prompt. Assigning all their subsequent usage to the original tool declarations would inflate the estimate even when no tool ran. For planning, keep a separate reserve for work the service may perform. A [compaction setting](https://developers.openai.com/api/docs/guides/compaction) cannot predict what the service will retain.

### PDF uncertainty

In that earlier comparison, seven requests in the first row accounted for 7,156 of the remaining 9,839 tokens of absolute error. They reuse two single-page PDFs. In Pydantic AI recordings for `gpt-6.1-terra`, replacing the same PNG with the same PDF changed [Chat](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_file_format_support/test_probe%5Bopenai_chat-user_prompt%5D.yaml) from 36 to 245 tokens and [Responses](https://github.com/pydantic/pydantic-ai/blob/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_file_format_support/test_probe%5Bopenai_responses-user_prompt%5D.yaml) from 37 to 52. The earlier Tocolo estimate changed from 38 to 1,136 in both cases. A substitution measures the difference between attachments. It cannot isolate the visual allowance for a page.

[OpenAI's file guide](https://developers.openai.com/api/docs/guides/file-inputs#pdf-detail-levels) describes model-dependent automatic detail. The December 13 [Responses estimates](direct-preflights.md#openai-responses-pdfs) preserve the original file order and detail in user input and function results. Returning to the 458 direct inputs without executable hosted tools, total absolute error fell from 9,839 to 4,084 tokens. Exact matches stayed at 269. Counts within one token increased from 328 to 334.

The implemented profiles include GPT-4o, GPT-4.1, GPT-5 mini and nano, GPT-5.2, GPT-5.4 and its mini and nano variants, GPT-5.5, GPT-5.6 Luna, GPT-6.1 Terra and GPT-6.3 Astra. Automatic detail follows high on the last three and low on the others. The 4o and 4.1 estimates use image tiles. More recent profiles use a measured patch or tile grid, including [estimates for partial images and diagrams](direct-preflights.md#figures-on-a-page) on patch-based models. These are empirical rules for [specific IDs](../../src/request/openai/pdf.rs).

Chat and standalone file counts retain the fixed page estimate. Keep their errors separate. The [pinned replay](../live-verification.md#complex-request-regressions) checks both PNG substitutions, and the [document tests](../../tests/request_media/documents.rs) cover mixed pages, inherited geometry and fallback.
