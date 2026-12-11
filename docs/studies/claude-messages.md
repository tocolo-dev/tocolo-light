# Counting Claude Messages locally

Use `Counter::user_message`, Python’s `user_message`, or Node’s `userMessage` to estimate the input for **one nonempty user string**. The package includes the Claude vocabularies. No asset download is required. The counter applies each model’s whitespace and message framing rules. Custom system instructions, tools, previous turns, cache accounting and output tokens require different accounting. [Supported identifiers](../models.md#single-user-prompts)

```python
from lexcount import Counter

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

## Measured complete requests

We compared the public package method to recorded request totals without subtracting a frame. Cloudflare’s catalog includes 38 qualifying receipts across 15 provider aliases. All 38 matched. Nine of those receipts also identify one of three dated snapshots. Each snapshot produced the same result as its alias. For streams the scorer reads the input count from the initial message event and checks for a complete stream. Some requests specify thinking or output options. Agreement on those examples leaves other option combinations unverified. [Recorded requests](https://github.com/cloudflare/cloudflare-docs/tree/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models) · [Counts and response IDs](../evidence/claude-message-results.json)

Fable 5.2 reported 24 on the recursion question, compared with 19 on Opus 4.5, 27 on Opus 4.7 and 22 on Opus 4.8. The public Fable 5.2 and Fable 5.1 receipts also agree on two requests outside the single-user method, one with a system instruction (40) and one with previous turns (105). Haiku 5.5 reported 40, 38 and 23 on a classification request, an extraction request and a checklist request respectively. These observations test the family mapping on a small set of inputs. The inferred vocabularies still carry estimate quality. [Fable 5.2 receipts](https://github.com/cloudflare/cloudflare-docs/blob/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models/anthropic-claude-fable-5.2.json) · [Haiku 5.5 receipts](https://github.com/cloudflare/cloudflare-docs/blob/d249ca92b72d010e182c746768489e7ac5e0edd6/src/content/catalog-models/anthropic-claude-haiku-5.5.json)

| Corpus | Coverage | Complete totals matched |
| --- | --- | ---: |
| Token Count Compare | The same 31 prompts on seven Claude IDs | 217/217 in 1.29.0, up from 215/217. Both corrected counts were on Opus 4.6. |
| Rosetta Code holdout and MultiPL-E | 272 shared code inputs each on Opus 4.5, Opus 4.7 and Opus 5 | 816/816 |
| tokwc development fixtures | Boundary and Unicode cases on eight modern Claude IDs | 3,024/3,024 |

Development fixtures test implementation agreement. The other corpora test performance on independently recorded inputs or material held out by the vocabulary researchers. The resulting sample sizes describe the available evidence for each model. [Token Count Compare](https://github.com/williamliu-ai/token-count-compare/tree/c66f57da4ba4f9980d3002a30a448fa6fac8e143) · [ctok holdout counts](https://github.com/sanderland/ctok/tree/07b303129759284e2cc13369453b69aeb569a278/tests/fixtures) · [tokwc fixtures](https://docs.rs/crate/tokwc/0.1.0/source/tests/fixtures/claude_api.jsonl)

Build the release library and set `LEXCOUNT_LIBRARY` to its absolute path. Provide both Git checkouts and the `claude_api.jsonl` file from tokwc 0.1.0. The replay checks the pinned Git objects and the SHA-256 of each downloaded source. It can run offline once the catalog files are present.

```sh
python3 scripts/eval/score_claude_messages.py --compare ./token-count-compare --ctok ./ctok \
  --tokwc ./tokwc-0.1.0/tests/fixtures/claude_api.jsonl --sources ./sources --fetch --output claude.json
```
