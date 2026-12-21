# How Light compares with other token estimators

On the English set, Light Balanced had lower token-weighted error than
TokenEstimate, ToCount, TokenX and ZLogic on their respective targets.
Balanced took 0.17× the time of TokenEstimate
in Go and 0.21× the time of ZLogic’s built-in model in Node.js.
ToCount’s direct English formula took 0.52× the time of Balanced
in Python. TokenEstimate was more accurate on Chinese text with Kimi K2.

Compare times within each language. The tests run each implementation in the
same process on the same strings. Each timing table gives warm elapsed
nanoseconds per English text, plus ratios against the character rule and
Balanced. The final three columns report weighted absolute percentage error
(WAPE). Lower is better for both time and error.

[Inputs](tokenx.md) include 29,748 English prompts and replies,
6,082 mostly multilingual texts and 268 technical documents.
References count raw text without framing. We sum absolute count differences
and divide by the total reference tokens. A lower WAPE does not imply that
a method wins on every example or has a guaranteed error bound.

## Which estimate was closer on each English text?

Each row pairs the same input with its tokenizer reference. Ties mean the
two absolute errors were equal. The last two columns are mean absolute
misses in tokens, so errors on longer texts can matter more.

| Peer | Reference | Balanced closer | Ties | Peer closer | Balanced MAE | Peer MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TokenEstimate | Kimi K2 | 18,445 | 3,206 | 8,097 | 5.41 | 9.63 |
| ToCount English | o200k_base | 20,922 | 2,905 | 5,921 | 4.59 | 8.57 |
| ZLogic built-in (Python) | o200k_base | 18,914 | 5,345 | 5,489 | 4.59 | 10.85 |
| TokenX | o200k_base | 12,053 | 7,158 | 10,537 | 4.59 | 5.24 |

## Go · Kimi K2

[TokenEstimate v0.1.0](https://github.com/infinigence/tokenestimate/tree/v0.1.0)
ships a Kimi K2 preset. We used its default and the documented
`WithSampling(1000, 500)` variant. Light uses its `kimi` profile. We loaded
the original [Kimi K2 vocabulary and split pattern](https://huggingface.co/moonshotai/Kimi-K2-Instruct/tree/fd1984e2b7a3350dbf7305fe73a4ede25c14de50)
in tiktoken and verified that all 36,098 ordinary-text counts agree with the
saved local Kimi labels. ZLogic has no Kimi baseline in this release.

| Method | English ns | vs / 4 | vs Balanced | English error | Multilingual error | Technical error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bytes / 4 | 0.97 | 0.01× | 0.00× | 18.02% | 18.31% | 8.90% |
| Characters / 4 | 126.77 | 1.00× | 0.62× | 17.94% | 43.14% | 8.91% |
| Light Tiny | 61.23 | 0.48× | 0.30× | 14.25% | 8.08% | 10.34% |
| Light Fast | 143.19 | 1.13× | 0.70× | 7.58% | 6.05% | 6.20% |
| Light Balanced | 203.35 | 1.60× | 1.00× | 6.26% | 4.67% | 3.72% |
| Light Full | 254.75 | 2.01× | 1.25× | 6.03% | 4.54% | 2.02% |
| TokenEstimate | 1,201.89 | 9.48× | 5.91× | 11.14% | 18.82% | 9.45% |
| TokenEstimate sampled | 993.82 | 7.84× | 4.89× | 11.34% | 18.90% | 9.82% |
| ZLogic generic prior | 2,674.34 | 21.1× | 13.2× | 18.81% | 64.98% | 6.84% |
| ZLogic mixed fit | 2,688.01 | 21.2× | 13.2× | 22.18% | 17.40% | 5.56% |

Go's character rule counts runes. Its byte rule reads a stored length.
Light includes cgo and whole-string UTF-8 validation. TokenEstimate is pure
Go. Sampling still needs the rune count. On the technical set the sampled
variant took 0.40× as long as the default.

**Chinese is an exception.** Balanced had lower error than TokenEstimate
in 11 of 12 XQuAD languages. On 480 Chinese inputs, Light's signed bias
was +17.00% relative to the reference. Full made little difference.
The issue persists when Light scores the entire text.

| XQuAD | Texts | Balanced | Full | TokenEstimate | Sampled |
| --- | ---: | ---: | ---: | ---: | ---: |
| ar | 480 | 3.01% | 2.82% | 13.21% | 13.12% |
| de | 480 | 4.38% | 4.32% | 10.27% | 10.53% |
| el | 480 | 2.77% | 2.62% | 15.04% | 15.20% |
| en | 478 | 6.92% | 6.58% | 7.60% | 7.79% |
| es | 480 | 5.29% | 5.41% | 9.79% | 11.22% |
| hi | 480 | 4.45% | 4.42% | 15.66% | 15.66% |
| ro | 480 | 4.97% | 4.87% | 32.34% | 31.34% |
| ru | 480 | 4.77% | 4.16% | 20.80% | 20.82% |
| th | 480 | 3.66% | 3.51% | 29.18% | 29.18% |
| tr | 480 | 5.37% | 5.48% | 27.92% | 28.07% |
| vi | 480 | 3.47% | 3.39% | 16.83% | 16.89% |
| zh | 480 | 18.26% | 18.11% | 11.39% | 11.39% |

### Three additional Kimi checks

After seeing the Chinese result we tested the three East Asian articles
in [TokenX’s fixtures](https://github.com/johannschopplich/tokenx/tree/v2.2.1/test/fixtures/texts).
Each article contributes a single whole-document result and a separate
paragraph result. The latter scores nonempty trimmed blocks split at blank
lines. These are correlated pieces of one article per language. Each row
uses Kimi K2 as the reference and the Go implementations.

| Article | Balanced | Full | TokenEstimate | Sampled | ZLogic mixed fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Japanese · whole | 14.52% | 5.74% | 9.92% | 10.42% | 4.45% |
| Japanese · 74 paragraphs | 7.96% | 7.90% | 10.70% | 10.70% | 5.74% |
| Korean · whole | 8.32% | 7.41% | 7.06% | 5.44% | 1.35% |
| Korean · 53 paragraphs | 6.97% | 6.97% | 7.76% | 7.76% | 4.68% |
| Chinese · whole | 27.04% | 18.91% | 0.84% | 0.47% | 23.63% |
| Chinese · 62 paragraphs | 19.02% | 19.17% | 7.94% | 7.94% | 23.27% |

## Python · o200k_base

[ToCount 0.5](https://github.com/openscilab/tocount/tree/v0.5) exposes both
a universal ruleset and tokenizer-specific linear formulas. O200K English
direct calls `linear_tokens_estimator_english` from the O200K submodule.
English and all languages call `estimate_text_tokens` with the selected
enum bound in advance. The direct and public English calls returned identical
counts on all inputs. The published wheel omitted imported subpackages, so
we ran the unmodified tagged source.

| Method | English ns | vs / 4 | vs Balanced | English error | Multilingual error | Technical error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Characters / 4 | 38.45 | 1.00× | 0.17× | 18.80% | 23.30% | 9.43% |
| Light Tiny | 88.00 | 2.29× | 0.40× | 11.66% | 10.43% | 10.85% |
| Light Fast | 176.26 | 4.58× | 0.80× | 6.77% | 7.90% | 6.30% |
| Light Balanced | 221.37 | 5.76× | 1.00× | 5.38% | 6.22% | 3.71% |
| Light Full | 269.57 | 7.01× | 1.22× | 4.98% | 6.06% | 2.06% |
| ToCount English direct | 114.71 | 2.98× | 0.52× | 10.04% | 29.96% | 21.47% |
| ToCount English | 353.12 | 9.18× | 1.60× | 10.04% | 29.96% | 21.47% |
| ToCount all languages | 350.20 | 9.11× | 1.58× | 14.85% | 27.27% | 18.67% |
| ToCount universal | 45,398.87 | 1,181× | 205× | 20.88% | 83.62% | 13.32% |
| ZLogic built-in | 52,793.17 | 1,373× | 238× | 12.71% | 13.48% | 7.11% |
| ZLogic mixed fit | 53,206.89 | 1,384× | 240× | 22.55% | 14.02% | 4.90% |

The linear estimates read Python's stored character count, apply a slope
and intercept, then round. That makes them particularly cheap on long texts.
On the technical set the direct English function took 117 ns versus
739 ns for Balanced. Light's wheel uses its native accelerator.
ZLogic and ToCount run Python code. The inline baseline uses `(len(text)+3)//4`.

## Node.js · o200k_base

This run adds ZLogic to the [Tocolo and TokenX experiment](tocolo.md).
The JavaScript rule uses UTF-16 code units. Both Tocolo APIs return the
full local count on these texts. The linked experiment covers larger
documents where sampling actually starts, CPU time and first use.

| Method | English ns | vs / 4 | vs Balanced | English error | Multilingual error | Technical error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Length / 4 | 3.48 | 1.00× | 0.01× | 18.80% | 23.30% | 9.43% |
| Light Tiny | 198.20 | 57.0× | 0.49× | 11.66% | 10.43% | 10.85% |
| Light Fast | 293.83 | 84.5× | 0.73× | 6.77% | 7.90% | 6.30% |
| Light Balanced | 402.11 | 116× | 1.00× | 5.38% | 6.22% | 3.71% |
| Light Full | 525.67 | 151× | 1.31× | 4.98% | 6.06% | 2.06% |
| Tocolo regular | 2,328.56 | 670× | 5.79× | 0.00% | 0.00% | 0.00% |
| Tocolo sampled | 3,547.64 | 1,021× | 8.82× | 0.00% | 0.00% | 0.00% |
| TokenX | 9,059.95 | 2,606× | 22.5× | 6.14% | 21.11% | 3.47% |
| ZLogic built-in | 1,935.12 | 557× | 4.81× | 12.71% | 13.48% | 7.11% |
| ZLogic mixed fit | 1,956.55 | 563× | 4.87× | 22.55% | 14.02% | 4.90% |

## Rust · o200k_base

Both counters borrow valid UTF-8. The relative cost column uses a Unicode
scalar scan. The byte rule reads the known length. Light and ZLogic both
run compiled Rust code with the same release settings.

| Method | English ns | vs / 4 | vs Balanced | English error | Multilingual error | Technical error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bytes / 4 | 0.70 | 0.03× | 0.00× | 18.91% | 33.47% | 9.42% |
| Characters / 4 | 25.65 | 1.00× | 0.16× | 18.80% | 23.30% | 9.43% |
| Light Tiny | 14.27 | 0.56× | 0.09× | 11.66% | 10.43% | 10.85% |
| Light Fast | 106.86 | 4.17× | 0.65× | 6.77% | 7.90% | 6.30% |
| Light Balanced | 164.34 | 6.41× | 1.00× | 5.38% | 6.22% | 3.71% |
| Light Full | 214.08 | 8.35× | 1.30× | 4.98% | 6.06% | 2.06% |
| ZLogic built-in | 3,001.93 | 117× | 18.3× | 12.71% | 13.48% | 7.11% |
| ZLogic mixed fit | 2,946.63 | 115× | 17.9× | 22.55% | 14.02% | 4.90% |

## How calibration affects the result

[ZLogic token-calibrator 1.0.1](https://github.com/zlogic-labs/token-calibrator/tree/ef0e5485c27ec050e6b6f0111d44ddd74df1bed7)
can use shipped model rates or update them from labeled examples. We used
the Python trainer with its default settings, then loaded the same matrices
into each port's reusable `TokenEstimator`. Observation and setup time are
excluded. The mixed fit sees all 33,030 Light fitting examples, including
random strings, repeated characters and synthetic edge cases.

After seeing the mixed results we tested how much **training mix** matters.
This exploratory check gives ZLogic advance knowledge of the broad workload.
Each domain fit sees only the specified subset of the original fitting set.
All four models use the same partition. No development or evaluation texts
were used to train any method in these experiments. The overlap check covers
our fitting data. We cannot rule out overlap in third-party pretraining.

| Evaluation | Fit categories | Fit texts |
| --- | ---: | ---: |
| English | Prose, brief and writing | 4,795 |
| Multilingual | Translated, messages and language | 8,898 |
| Technical | Rust and technical | 5,059 |

The table uses the Python estimates so each comparison uses one rounding
convention. Stock means a shipped baseline for GPT-4o, GPT-4 and Llama
3.1 8B, and the generic prior for Kimi. ToCount has no Kimi-specific option.
The two ToCount columns use the corresponding tokenizer profiles. Both
ZLogic fits use exact raw-text labels supplied locally, without API calls.

| Target and set | Balanced | Stock | Mixed fit | Domain fit | ToCount English | ToCount all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-4o · English | 5.38% | 12.71% | 22.55% | 14.45% | 10.04% | 14.85% |
| gpt-4o · Multilingual | 6.22% | 13.48% | 14.02% | 15.39% | 29.96% | 27.27% |
| gpt-4o · Technical | 3.71% | 7.11% | 4.90% | 8.25% | 21.47% | 18.67% |
| gpt-4 · English | 6.02% | 18.17% | 20.12% | 13.66% | 10.57% | 21.80% |
| gpt-4 · Multilingual | 3.46% | 14.71% | 21.80% | 21.39% | 59.02% | 54.59% |
| gpt-4 · Technical | 3.85% | 4.77% | 6.01% | 7.97% | 20.28% | 15.67% |
| llama-3.1-8b · English | 6.09% | 17.28% | 20.28% | 13.98% | 10.43% | 17.83% |
| llama-3.1-8b · Multilingual | 6.10% | 10.48% | 56.53% | 58.62% | 36.79% | 32.21% |
| llama-3.1-8b · Technical | 3.83% | 4.46% | 5.64% | 7.96% | 20.47% | 15.96% |
| kimi-k2 · English | 6.26% | 18.76% | 22.18% | 12.71% | — | — |
| kimi-k2 · Multilingual | 4.67% | 64.98% | 17.40% | 16.17% | — | — |
| kimi-k2 · Technical | 3.72% | 6.84% | 5.56% | 6.89% | — | — |

Training on closer material helped the GPT-4o English result relative to
the full mixed fit, but the built-in rates still had the lowest error of
the three ZLogic options there. The mixed fit helped on technical material.
A different stream of observations can yield different results.

## Reproducibility

- macOS-27.2.1-arm64-arm-64bit-Mach-O, CPython 3.13.1, tiktoken 0.14.0,
  Node v22.17.0, go version go1.27.4 darwin/arm64, rustc 1.100.1 (20ddd0171 2026-11-25).
  We compiled ZLogic's TypeScript with TypeScript 5.9.3 using the project's build settings.
- Three processes per language. Each process warmed the counters, calibrated
  whole-set passes to at least 3 ms, then rotated the methods through 11
  timed batches. Each value is the median of three process medians. Ratios
  use those medians before rounding for display. The length rule includes
  loop overhead. Values near the timing floor vary between runs.
- The two Node tables in this repository come from independent runs with
  different sets of methods. Avoid mixing times across experiments. The
  Python, Go, Rust and Node bindings have different conversion and dispatch
  costs. Each language table uses that implementation's actual predictions.
  We required exact agreement across Light ports. For ZLogic, Python rounds
  ties to even and the other ports can differ by one token.
- [Measurement commands](../lab/README.md#other-estimators) and
  [aggregate measurements](peers.json) include both the methodology and
  per-workload times. Only summaries ship with the repository.
