# Sonar Reasoning Pro text estimates

Lexcount 1.23.0 uses the Llama 3.3 70B Instruct tokenizer to estimate raw text for the historical Perplexity Chat Completions model `sonar-reasoning-pro`. Install its pinned tokenizer with the existing fetch command. The counter reports estimate quality. With an empty cache it still returns the labeled o200k_base fallback. The original endpoint’s vocabulary and any later Agent API preset remain unverified. [Artifact selection](../../data/text_mappings.json) · [Perplexity endpoint migration](https://community.perplexity.ai/t/sonar-is-moving-to-the-agent-api/5802)

Across 18 revisions of RubyLLM, 66 distinct public recording files preserve 96 successful interactions from January through September 2026. Deduplicating by the provider response ID leaves 72. The replay checks the requested and served model, endpoint, reported totals, finish reason and the complete concatenation of streamed text. Each row below counts distinct pairs of visible content and reported usage in that group. For multi-turn input, the local prediction sums the raw counts for the submitted message contents. [Pinned source history](https://github.com/crmne/ruby_llm/tree/883e366ef5ba606d29bc3fe087ed848b69be602c/spec/fixtures/vcr_cassettes) · [Per-receipt results, content hashes and source links](../evidence/sonar-history-results.json)

| Recorded group | Cases | o200k_base exact | Llama 3.3 exact | Sum of absolute errors, o200k_base → Llama 3.3 |
| --- | ---: | ---: | ---: | ---: |
| Single user message | 4 | 2 | 2 | 2 → 2 |
| Three-message input with plain text fields | 13 | 4 | 4 | 11 → 10 |
| Three-message input also carrying prior reasoning | 8 | 1 | 5 | 20 → 9 |
| Reply without think markup | 51 | 26 | 41 | 67 → 23 |
| Reply containing think markup | 19 | 1 | 4 | 1,104 → 836 |

**How much confidence to place in the estimate.** The four single-user observations came from just two different questions, each recorded with two totals one token apart. Plain follow-ups provide little separation. Eight other follow-ups include separate copies of earlier reasoning alongside the message content. The score measures visible content alone against the whole request in that group. With Llama 3.3, the largest error rose from five to six tokens even though total error fell. A generated reply can also re-encode to a different length. The 51 plain replies give stronger evidence about ordinary English segmentation than the small set of user questions.

The bundled cl100k_base control tied Llama 3.3 on the 51 plain English replies. An independent Chinese receipt from the earlier candidate screen distinguishes them: Llama 3.3 counted the reported 442 tokens, cl100k_base counted 609 and o200k_base counted 402. A previously reported long request remains unexplained at 250 tokens versus 380 with Llama 3.3. These limits are why the package exposes a partial estimate. [Chinese receipt](https://community.perplexity.ai/t/3555/1) · [Long request](https://github.com/perplexityai/api-discussion/issues/312) · [Earlier 46-tokenizer comparison](../evidence/catalog-candidate-results.json)

## Replay locally

Build the release library, set `LEXCOUNT_LIBRARY` to its absolute path, and install the Sonar and DeepSeek-R1 tokenizers in the same local cache. The evaluation environment uses PyYAML, botocore, tiktoken and tokenizers. A full RubyLLM Git history identifies the source blobs. The first replay fetches those archived files and verifies their Git hashes. Later replays can use the populated source directory offline.

```sh
git clone --filter=blob:none --no-checkout https://github.com/crmne/ruby_llm ruby_llm
python scripts/fetch_tokenizer.py sonar-reasoning-pro --cache tokenizers
python scripts/fetch_tokenizer.py deepseek-ai/DeepSeek-R1 --cache tokenizers
python scripts/eval/score_sonar_history.py --repo ruby_llm --cache tokenizers --sources sonar-history --fetch --output sonar.json
```
