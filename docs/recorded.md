# What did real requests report?

We replayed 100 English and Japanese reading prompts against 1,000
archived usage totals. The five OpenAI names in those records shared
one raw-text count. Other providers were harder to interpret. A request
total can include things we cannot reconstruct from the text.

## Raw text and a common offset

For all 500 OpenAI readings, the logged input count was exactly six
tokens above the ordinary o200k count. The same equality held for 93
additional recordings of 31 mixed prompts in the pinned Tocolo fixtures.
The reading archive labels the routes GPT-6 Astra, Sol and Luna, and
GPT-6.1 Sol and Terra. Only the first three appear in the mixed fixtures.

This checks an assumption for **these requests**. It gives no universal
framing rule for messages, tools or future model versions. We counted
the shared text once and kept the offset out of the estimator. The
following errors use independent tiktoken 0.14.0 raw counts.

| Texts | o200k tokens per prompt | Bytes ÷ 4 | Characters ÷ 4 | V2 Balanced | Fast | Balanced | Incremental |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English, 50 | 1,057–9,240 | 4.90% | 3.05% | 1.45% | 1.76% | 1.59% | 1.08% |
| Japanese, 50 | 1,621–14,178 | 8.65% | 68.67% | 0.90% | 1.57% | 1.06% | 0.58% |
| Mixed, 31 | 61–11,094 | 14.34% | 15.45% | 2.24% | 2.94% | 1.99% | 1.54% |

The earlier [V2](v2.md) did particularly well on the long readings.
[Incremental](stream.md) counts the whole text once, here in two
chunks. It can beat the regular Fast and Balanced samples when we
can afford to read every byte.

## When the request and a text reference disagree

These are weighted differences on the same 50 prompts per language.
The first two columns compare our raw Balanced estimate against the
**logged request**. The next two compare that same estimate against
the **text-only count archived by Tocolo**. Either comparison can be
misleading on its own.

| Recorded route | Request EN | Request JA | Archived text EN | Archived text JA |
| --- | ---: | ---: | ---: | ---: |
| Gemini 4 Argon | 1.63% | 2.41% | 1.58% | 4.36% |
| Gemini 4 Carbon | 1.63% | 2.09% | 1.58% | 4.36% |
| Gemini 4 Hydrogen | 2.00% | 2.09% | 1.58% | 4.36% |
| Gemini 4 Neon | 2.55% | 5.83% | 1.58% | 3.69% |
| DeepSeek Flash | 1.18% | 1.33% | 1.12% | 1.27% |

For example, the reported total minus the archived text reference for
Gemini 4 Neon in English ranged from 24 to 788 tokens. For Argon in
Japanese it ranged from −322 to +535. Different tokenizer assumptions,
framing or other request behavior could all affect the comparison.
There is no reliable fixed adjustment here.

The Gemini routes use the [totals-only experiment](routes.md), with
the Gemini 4 family for the first three and the Gemma 2 proxy for Neon.
DeepSeek uses our local V3 family as an approximation for the recorded
V4.1 Flash route. The archived tokenizer digest differs. Neither this
mapping nor the Gemini estimates are included as extra independent
tokenizers in the main [transfer test](transfer.md).

## Evidence

The [replay](../lab/recorded.py) reconstructs each question with its
expanded chapters from the [upstream reading archive](https://github.com/7shi/bou-thakuranir_haat/tree/cbeeb7664c701fd4b93938d2ba5fc59fbf5c5bc2/qa-eval/results).
It reads a pinned preamble as a literal without executing the upstream
client. All prompt hashes, chapter selections and usage totals matched
the pinned Tocolo evidence. The [report](recorded.json) lists each
recording commit, method and table hash. The smaller common-prompt
comparison relies on the Tocolo fixture and its saved counts.

The chapters recur across questions. We used these historical
prompts for validation. No provider was contacted and no
private user prompts were used. See [reproduction steps](../lab/README.md#archived-request-totals).
