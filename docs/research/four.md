# Commands, conversations and tool schemas

On 30,261 new inputs, **Corrected took 44 ns per text with 4.12% weighted
error**. Reading both byte alignments through 4 KiB lowered error to 3.87%
for 68 ns. The latter is still at least 17× faster than regular Tocolo on
each of the five timed families. Both estimates miss the 5% target for some
tokenizer families. Commands are the hardest part of the test.

## What would I use?

If latency matters most, the new four-byte Patch got close to Direct for
a smaller cost in time and memory. For general use, Corrected is a stronger
candidate. We kept the existing methods and the experimental scorers
separate. None of these experiments changes the Rust or binding APIs.

| Rust method | Weighted error | Families under 5% | ns per text | CPU J per million texts | Speedup vs regular |
| --- | ---: | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 27.20% | 0 | ~0.7 | ~0.005 | ~2,240× |
| Unicode scalars ÷ 4 | 32.24% | 0 | 13.2 | 0.089 | 114× |
| V2 Fast | 8.28% | 0 | 33.0 | 0.233 | 46× |
| V2 Balanced | 7.30% | 0 | 50.1 | 0.366 | 30× |
| Three-byte stride, 768 B | 6.47% | 2 | 24.7 | 0.170 | 61× |
| Direct | 5.34% | 9 | 29.3 | 0.217 | 52× |
| Corrected, 1 KiB | 4.41% | 13 | 40.0 | 0.291 | 38× |
| **Corrected** | **4.12%** | **13** | **44.3** | **0.330** | **34×** |
| **Corrected, both alignments** | **3.87%** | **15** | **67.5** | **0.513** | **22×** |
| Tocolo sampled | 0% on timed families | — | 1,524 | 9.562 | 0.98× |
| Tocolo regular | 0% | 19 | 1,507 | 9.448 | 1× |

Weighted error is the sum of absolute misses divided by the total reference
tokens, averaged equally over 19 [local tokenizer families](panel.md).
Time and energy are medians across o200k, Gemma 4, Llama 4, Qwen 4 and Kimi
on one M5 Max. Speedup uses within-family ratios. One CPU joule per million
calls equals one microjoule per call. These [task energy estimates](energy.md)
include worker CPU work. Setup, loading tables and encoding strings are
outside the timed section. A stored length and integer division take so
little time that loop overhead matters.

**Why does a length rule sometimes look good?** With the byte rule the
signed errors averaged +0.45%, even as absolute errors totaled 27.20%.
Overcounts and undercounts can cancel in an aggregate. Even knowing the
actual distribution of answers in advance, predicting the best single
number per UTF-8 length and family would still have 15.78% weighted error.
With both lengths it would be 9.07%. See the [length-only bound](world.md#can-we-beat-dividing-by-four-without-touching-the-contents).

## How much could one request miss by?

| Text | Count | Bytes ÷ 4 | V2 Balanced | Direct | Corrected | Both alignments |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Commands in 51 locales | 25,876 | 34.80% | 13.06% | 6.66% | 5.45% | 4.97% |
| Conversation prompts | 1,582 | 20.30% | 4.39% | 5.61% | 4.33% | 4.09% |
| Conversation replies | 2,539 | 22.30% | **3.42%** | 4.93% | 3.50% | **3.42%** |
| Question and tool JSON | 264 | 14.93% | 2.82% | 2.13% | 1.85% | 1.76% |

For fewer than 20 reference tokens, Corrected missed by 0.83 tokens on
average. 83.3% were within one token and 38.9% were exact. Both alignments
improved those to 0.76 tokens, 86.1% and 41.9%. At 20 tokens or more, 77.1%
of Corrected estimates and 79.2% of the two-alignment estimates were within
5% of the correct count. These are averages of per-family rates.

The highest Corrected family error was 5.50% on Mistral Large. GPT-5.5's
o200k had 5.34%, Llama 4 had 5.34%, Gemma 4 had 5.27%, Qwen 3.5 had 5.05%
and Qwen 4 had 5.03%. With both alignments the first four remained above
5%. The 4.12% headline is a workload average. Use exact counting for hard
limits.

## What other estimators did on these inputs

These are calls to the indicated implementations on the same prepared
strings. Compare error within each target. Time includes language and API
overheads. A native Rust time alone cannot predict a Python or Node user's
speedup. See the [same-runtime comparison](peers.md) for V1 and the
[binding experiments](distribution-lab.md) for V2.

| o200k target | Runtime | Weighted error | ns per text | CPU J per million texts |
| --- | --- | ---: | ---: | ---: |
| Characters ÷ 4 | Python | 23.62% | 25 | 0.196 |
| [ToCount 0.5](https://github.com/openscilab/tocount/tree/v0.5), English | Python | 18.11% | 313 | 2.520 |
| ToCount, all languages | Python | 27.42% | 312 | 2.522 |
| ToCount, default | Python | 52.64% | 27,499 | 201.324 |
| [ZLogic token-calibrator 1.0.1](https://github.com/zlogic-labs/token-calibrator/tree/ef0e5485c27ec050e6b6f0111d44ddd74df1bed7), built-in | Python | 16.76% | 16,054 | 105.910 |
| [TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1) | Node | 18.87% | 2,748 | 20.681 |
| Corrected | Rust | 5.34% | 44 | 0.330 |
| Tocolo regular | Rust | 0% | 1,448 | 9.106 |
| Tocolo sampled | Rust | 0% | 1,489 | 9.171 |

For TokenX vs Corrected, Corrected was closer on 22,436 texts, TokenX
was closer on 3,176, and 4,649 tied. ZLogic used its built-in GPT-4o
profile for this shared tokenizer. Calibrating ZLogic on a specific domain
can change the result. ToCount's default is its universal estimator.

| Kimi target | Runtime | Weighted error | ns per text | CPU J per million texts |
| --- | --- | ---: | ---: | ---: |
| Bytes ÷ 4 | Go | 19.39% | ~1 | 0.008 |
| [TokenEstimate 0.1.0](https://github.com/infinigence/tokenestimate/tree/v0.1.0), Kimi K2 | Go | 20.54% | 603 | 4.073 |
| TokenEstimate, sampled | Go | 20.92% | 555 | 3.805 |
| Corrected | Rust | 3.62% | 44 | 0.330 |
| Tocolo regular | Rust | 0% | 1,758 | 11.570 |
| Tocolo sampled | Rust | 0% | 1,796 | 11.736 |

## Can a single lookup cover four bytes?

Training uses the same calibration rows as the [multilingual study](world.md).
For a block ABCD, keep B and C intact. High also keeps the high four bits of
A and D. Middle uses the high four bits of A and low four bits of D, yielding
one contiguous bit field on a little-endian word. Mini keeps just two high
bits on each edge. Patch adds a signed residual indexed by a hash of all
four bytes. The base table stores one byte per entry with a 1/64-token step
and a −0.5 token offset. Large local scores above 3.484375 saturate.
All scorers keep the true ends and use bounded, distributed windows when
the input exceeds their budget.

| Lookup | Table per family | Mixed error | Mixed ns | Application error | Application ns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier three bytes out of four | 16 MiB | 4.31% | 32.8 | 6.79% | 22.0 |
| High | 16 MiB | 4.59% | 37.3 | 8.48% | 21.4 |
| Middle | 16 MiB | 4.26% | 41.4 | 7.33% | 22.3 |
| Mini | 1 MiB | 5.34% | 32.9 | 9.52% | 20.4 |
| Patch | 2 MiB | 3.58% | 52.5 | 6.15% | 25.8 |

Here the four new layouts use up to 4 KiB of interior bytes. The earlier
method uses its own 768 B of scored payload. Mixed is the 13,712-text
[validation panel](panel.md), timed on the same four families as the
multilingual study. The simpler skip often did better than compressing both
edges. Patch was competitive on that panel but missed the target on
applications. We kept all variants for further study.

For 40 mixed contexts around 128k tokens, Middle with a 1 KiB budget gave
4.68% median error at 144 ns. Direct at 1 KiB gave 4.44% at 199 ns.
Middle at 4 KiB gave 3.07% at 561 ns, Patch 2.83% at 799 ns. Full-budget
Corrected took 6.35 µs at 1.77%. These four-family medians describe a small
validation set.

## Evidence and scope

The new test used 512 matched test IDs from [MASSIVE 1.0](https://github.com/alexa/massive),
reviewed and retained messages from [OpenAssistant OASST1 validation](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/main/data)
and question plus function arrays from six [BFCL v4 files](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data).
We excluded 272 blank or duplicate rows and 2,147 with overlapping
passages. Many commands are translations of the same underlying request.
These are raw texts, including compact JSON as written. Provider chat
templates and billing overhead are outside this test.

Independent tiktoken and Hugging Face tokenizers checks matched all
574,959 reference counts. The earlier sets were validation. We saved
validation results and table digests before testing applications. The new
application set becomes validation for subsequent decisions. Timings used
three processes, five rotated trials each, targeting 100 ms per trial.
[All aggregates](four.json) include separate family errors, settings, checks
and process statistics. See [reproduction instructions](../lab/README.md#four-byte-lookups-and-application-inputs).
