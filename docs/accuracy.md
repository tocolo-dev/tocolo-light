# Accuracy of Token Estimates

Tocolo Light reports token-weighted absolute percentage error (**WAPE**): the
sum of absolute token count errors divided by the sum of reference tokens across
all evaluated text/profile pairs. Overcounts and undercounts do not cancel.

All headline measurements below evaluate the **unified default engine
(`tocolo-light-v3`, `TLV3` v5)** against pinned local `tocolo v2.1.0`
references. Exact local tokenizers (**19 families**) and closed-source
API-calibrated proxies (**7 families**, evaluated against the frozen `v2`
reference labels) are reported in separate columns, and all `policy19`,
`shapes`, `confirm`, and `fresh` panels were excluded from calibration.

## Unified Engine (`tocolo-light-v3`, `TLV3` v5 Default)

All **26/26 families** stay below **5% WAPE** on `policy19/everyday` (`19/19`
exact + `7/7` proxies), and all **19/19** exact families stay below **3.15%
WAPE** on `policy19/longform`:

| Panel / Workload | Texts | Mode | Exact 19 WAPE | Proxy 7 WAPE | All 26 WAPE | `chars / 4` WAPE |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `policy19/everyday` | 13,169 | **`Selective`** (default) | **2.59%** (max 3.00%, 19/19 ≤5%) | **2.53%** (max 3.68%, 7/7 ≤5%) | **2.58%** | 34.20% |
| `policy19/everyday` | 13,169 | **`Universal`** (no-arg) | **7.56%** | **12.27%** | **8.89%** | 34.20% |
| `policy19/longform` | 309 | **`Selective`** (default) | **1.90%** (max 3.10%, 19/19 ≤5%) | **1.96%**\* | **1.92%** | 63.42% |
| `policy19/longform` | 309 | **`Universal`** (no-arg) | **16.67%** | — | **16.76%** | 63.42% |
| `challenge10` (hard multilingual/code) | 24,275 | **`Selective`** (default) | **2.87%** (max **4.97%**, **19/19 ≤5%**) | **3.88%** (max 5.26%) | — | 54.61% |
| `documents17` | 832 | **`Selective`** (default) | **2.22%** (max 2.67%, 19/19 ≤5%) | **2.19%** (max 4.39%, 7/7 ≤5%) | — | 34.43% |
| `field14` | 42,343 | **`Selective`** (default) | **2.76%** (max 3.02%, 19/19 ≤5%) | **2.75%** (max 3.41%, 7/7 ≤5%) | — | — |
| `read18` | 6,866 | **`Selective`** (default) | **2.00%** (max 3.34%, 19/19 ≤5%) | **2.33%** | — | 66.87% |
| `confirm16` | 2,601 | **`Selective`** (default) | **3.29%** (max 3.79%, 19/19 ≤5%) | **3.52%** | — | — |
| `separators20` (delimiter stress) | 4,388 | **`Selective`** (default) | **8.05%** (max 14.50%) | **6.30%** | — | — |

Proxy rows use the frozen `labels.tsv` snapshot. On long-form text, six of
the seven proxies were within 5% WAPE. Grok was at 6.19%. Recomputing every
reference with Tocolo `727ecc034567bf57aceb989735b300f9329d9856` changed
two proxy families, Gemini 4 and Grok. On that snapshot, all seven proxy
families cleared 5% on these two panels. Pooled proxy WAPE was 2.50% on
everyday and 1.40% on long-form text. The 19 exact families were unchanged.

### Long-context agent transcripts

We evaluated each history as both plain text and structured records against
19 exact text references. The two renderings share content. A history is
the unit of reuse. The observations count both renderings and all references.
The `u5` and `u10` columns count underestimates among misses. FF and FR count
false fits and false rejections across seven caps. See the procedure below.

| Agent Suite | Mode | WAPE | Bias | `>5%` Misses (`u5`) | `>10%` Misses (`u10`) | `FF@5%` (`ovf5`) | `FR@0%` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Agent `fresh`** (`138` histories, `5,244` obs) | **`Selective`** | **1.377%** | `+0.649%` | **29** (`7`) | **0** (`0`) | **0** (`0`) | **56** |
| **Agent `fresh`** (`138` histories, `5,244` obs) | `Balanced` | **1.157%** | `+0.533%` | **35** (`8`) | **0** (`0`) | **0** (`0`) | **84** |
| **Agent `fresh`** (`138` histories, `5,244` obs) | `Full` | **1.002%** | `+0.525%` | **5** (`1`) | **0** (`0`) | **0** (`0`) | **56** |
| `shapes` (`928` histories, `35,264` obs) | **`Selective`** | **1.330%** | `+0.448%` | **343** (`106`) | **11** (`2`) | **0** (`0`) | **423** |
| `shapes` (`928` histories, `35,264` obs) | `Full` | **1.048%** | `+0.435%` | **241** (`67`) | **3** (`1`) | **0** (`0`) | **351** |
| `confirm` (`1,536` histories, `58,368` obs) | **`Selective`** | **1.332%** | `-0.041%` | **490** (`180`) | **4** (`0`) | **0** (`0`) | **651** |
| `confirm` (`1,536` histories, `58,368` obs) | `Balanced` | **1.253%** | `-0.072%` | **421** (`164`) | **0** (`0`) | **0** (`0`) | **636** |
| `confirm` (`1,536` histories, `58,368` obs) | `Full` | **1.031%** | `-0.086%` | **276** (`112`) | **1** (`0`) | **0** (`0`) | **520** |

The `fresh` histories were excluded from the fit. They have been examined
in multiple reviews, so treat these results as regression evidence. Relative
to `6ddcd2a`, Selective misses over 5% fell from 83 to 29 on `fresh`, 782 to
343 on `shapes` and 1,516 to 490 on `confirm`.

### Why `Universal` sits near the cross-model floor

When no model is supplied (`tokens(text)`), Tocolo Light uses the build-time
median of 10 frontier families (`Profile::Universal`). Because real tokenizers
such as `cl100k`, `o200k`, `gemma4`, and `qwen3` inherently disagree by 20–40%
on CJK, emoji, and code, the theoretical single-number cross-model Oracle floor
on `policy19/everyday` is ~8.0% across all 26 families. `Universal` achieves
**7.56% WAPE** on the 19 exact families (**8.89%** across all 26 families —
within 0.90 percentage points of the Oracle floor and nearly **4× more accurate** than
`chars / 4`), using an active table set of `192 KiB` (`317.0 KiB` raw /
`195.2 KiB` gz9 edge WASM).

## Budget Decisions, `tokens_range`, & Hard Limits

Aggregate WAPE does not bound every single prompt. Adversarial strings, unusual
delimiters (`separators20`), or short mixed-script inputs can miss by a larger
relative margin:

- **Enforcing limits**. Verify the complete outgoing request with the
  provider's counter or an exact tokenizer with the matching template. Use
  the provider's usage report for billing.
- **Empirical check near a limit**. For each of the 98,876 model and text
  pairs, we simulated seven caps from 8,192 through 524,288 tokens in powers
  of two. Raw Selective produced 807 false fits in 692,132 decisions. Sending
  every estimate within 5% of the cap to an exact counter would recheck
  14,353 decisions and leave zero false fits and ten false rejections.
  Across 80 remaining budgets, including allowances for output, the same
  rule rechecked 117,517 of 7,910,080 decisions. It left 53 false fits across
  nine histories and 71 false rejections. For example, at a limit of 119,808,
  Light estimated 113,745 and the reference counted 124,643. The estimate
  fell below the recheck band. The request exceeded the limit by 4,835
  tokens. Applications must implement their own verification. These tests
  cover raw text, excluding framing, tools, media and provider overhead.

- **What `tokens_range` returns**: `TokenRange.median` is the
  `Profile::Universal` central estimate (identical to `tokens(text)`, computed
  from the elementwise median tables rather than the literal median of the 10
  output counts). `low` and `high` are the minimum and maximum across
  `Universal` and the 10 frontier families; `high` is the largest model-family
  estimate, not a strict upper bound.

## Chat & Multimodal Accounting

- **Chat framing** (`chat_tokens`): sums per-message role/content/name estimates
  plus documented family framing tokens (`per_message`, `per_name`,
  `reply_primer`). Hidden provider system prompts and JSON tool schemas are
  excluded unless counted explicitly.
- **Multimodal metadata** (`media::Profile` / `MediaEstimator`): deterministic
  rules based on metadata and a pinned model catalog. Moving aliases and
  provider policies can change. See
  [media.md](media.md).

## Legacy `v1` Baseline

The archived first-generation `v1` engine (`tocolo_light::v1`, `--v1`,
`V1Estimator`, `~348 KiB` WASM) scored **5.22% WAPE** (`Balanced`) on the
6,082-text multilingual XQuAD/MT-Bench/HumanEval panel and **5.66%** on Dolly
English (versus 36.16% and 17.33% for `chars / 4`). Historical `v1` raw tables
and dataset descriptions are preserved in
[research/accuracy.tsv](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/accuracy.tsv),
[research/datasets.json](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/datasets.json), and
[research/tokenx.md](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/tokenx.md).

See [v3.md](v3.md) for architecture details and [benchmarks.md](benchmarks.md)
for paired CPU timings.
