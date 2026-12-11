# Estimating Nova 2 Lite text

Lexcount 1.12.1 uses the published Cohere Command A+ tokenizer as an estimate for raw text on `amazon.nova-2-lite-v1:0`. It improved predictions for differences between recorded Bedrock requests and for unseen replies. Amazon's published Ergo tokenizer performed worse on both sets. The evidence identifies a useful approximation. Nova 2 Lite's vocabulary and special-token rules remain unverified. [Bedrock model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-2-lite.html) · [Cohere tokenizer documentation](https://docs.cohere.com/v2/docs/tokens-and-tokenizers) · [Counts and sources](../evidence/nova2-recording-results.json)

| Public comparison | Previous o200k_base | Command A+ estimate |
| --- | ---: | ---: |
| 13 disjoint pairs of input texts, summed absolute error in the change in request size | 33 tokens | 14 tokens |
| Same input pairs, largest error | 10 tokens | 4 tokens |
| 50 diagnostic strings, exact matches | 26 | 29 |
| Same diagnostics, summed absolute error | 53 tokens | 49 tokens |
| Four multilingual Bedrock inputs following a greeting, summed absolute error | 7 tokens | 6 tokens |
| 84 held-out replies, summed absolute error against reported output with fitted offset | 454 tokens | 103 tokens |
| Same replies, summed absolute error directly from raw counts | 454 tokens | 285 tokens |
| 486 boundaries in 19 held-out streamed text blocks, compatible with tokenizer | 480 | 485 |

**Input differences.** We compared successful requests whose parsed payloads are identical except for one plain text block in the message history. Subtracting their reported input totals removes any common fixed request overhead. Each group varied one text block and held the other messages, tools and inference settings fixed. We collapsed repeated observations, excluded conflicting totals and selected disjoint text pairs by hash order. That left 13 pairs from 33 candidate differences. Command A+ matched five changes exactly, o200k_base matched three and Ergo matched two. The RubyLLM tests reuse workflows and are largely in English. On the separate multilingual measurements, Command A+ improved the German example and increased the error on Thai. On the 50 diagnostics, the largest error increased from eight to nine tokens. [RubyLLM fixtures](https://github.com/crmne/ruby_llm/tree/a450bbe4496420904f192004f2b533cc6a93cf0f/spec/fixtures/vcr_cassettes) · [Multilingual Bedrock replay](../evidence/nova-sonar-results.json) · [YFarmX diagnostics](../evidence/hosted-probe-results.json)

**Replies and streaming.** We selected Command A+ using the diagnostics and most recent RubyLLM snapshot, then replayed six earlier revisions. We excluded transfers with non-text output, incomplete replies, recognizable substitutions or conflicting reported totals from the reply comparison. The evaluation fitted one median offset on the latest 24 unambiguous replies for each candidate and applied it to the 84 earlier, distinct reply texts. The fitted offsets were zero for o200k_base and three for Command A+. The runtime returns the raw tokenizer count. Among nine streamed blocks in the latest snapshot, all 152 observed boundaries were compatible with Command A+ and 149 with o200k_base. Among the 486 boundaries on held-out blocks, one fell inside a Command A+ token. A Bedrock event can carry several tokens, so boundary agreement cannot establish an exact tokenization. [Pinned revisions, exclusions and errors](../evidence/nova2-recording-results.json)

**Shared prompts.** The Rust route agreed with a separate Python invocation of the selected tokenizer on all 31 application prompts, 56 edge cases and 50 diagnostic strings. Only the 50 diagnostics here supply comparable published Nova counts for those same strings. Install the external tokenizer once using `python3 scripts/fetch_tokenizer.py amazon.nova-2-lite-v1:0 --cache tokenizers`. The unprovisioned counter continues to return a labeled generic estimate. Strict text mode rejects this approximate mapping. [31-prompt matrix](../evidence/common-prompt-results.json) · [56-prompt matrix](../evidence/tokenizer-edge-results.json) · [50-prompt matrix](../evidence/hosted-probe-results.json)

## Reproduce

Build the release library and set `LEXCOUNT_LIBRARY` to its absolute path. Provision the tokenizers for Nova 2 Lite and Amazon Ergo. The source checkout supplies the Git trees for seven fixed revisions. The scorer fetches only matching public recording files and verifies each Git blob ID. It also uses the shared diagnostic prompt asset. A repeat run can omit `--fetch` and use the cached files offline.

```sh
python3 -m pip install PyYAML botocore tiktoken tokenizers==0.22.2
git clone --filter=blob:none --no-checkout https://github.com/crmne/ruby_llm ruby_llm
python3 scripts/fetch_tokenizer.py amazon.nova-2-lite-v1:0 --cache tokenizers
python3 scripts/fetch_tokenizer.py Amazon-FMR/Ergo --cache tokenizers
python3 scripts/eval/score_nova2_recordings.py --repo ruby_llm --cache tokenizers \
    --sources sources/nova2 --diagnostics sources/diagnostics --fetch --output nova2-recording-results.json
```
