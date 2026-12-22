# Accuracy of Token Estimates

Tocolo Light reports token-weighted absolute percentage error (**WAPE**): the
sum of absolute token count errors divided by the sum of reference tokens across
all evaluated text/profile pairs. Overcounts and undercounts do not cancel.

All headline measurements below evaluate the **unified default engine
(`tocolo-light-v3`)** on untouched held-out `policy19` and agent-transcript
panels against pinned local `tocolo v2.1.0` references. Neither `policy19` nor
the blind agent panels were used during calibration or weight tuning.

## Unified Engine (`tocolo-light-v3`, Default)

All **26/26 families** (19 exact local BPE/SPM tokenizers + 7 closed-source
API-calibrated proxies against live `tocolo v2.1.0`) stay below **5% WAPE** on
both `policy19/everyday` and `policy19/longform`:

| Panel / Workload | Texts | Mode | Exact 19 WAPE | Proxy 7 WAPE | `chars / 4` WAPE |
| --- | ---: | --- | ---: | ---: | ---: |
| `policy19/everyday` | 13,169 | **`Selective`** (default) | **2.66%** (max 3.07%, 70.9% w5) | **2.56%** (7/7 ≤5%) | 34.20% |
| `policy19/everyday` | 13,169 | `Fast` | **3.01%** (19/19 ≤5%) | **2.95%** (7/7 ≤5%) | 34.20% |
| `policy19/everyday` | 13,169 | **`Universal`** (no-arg) | **8.85%** | **9.64%** | 34.20% |
| `policy19/longform` | 309 | **`Selective`** (default) | **1.93%** (max 2.95%, 93.6% w5) | **1.98%** (7/7 ≤5%*) | 63.42% |
| `policy19/longform` | 309 | `Balanced` | **1.69%** (96.7% w5) | **1.78%** (7/7 ≤5%*) | 63.42% |
| `policy19/longform` | 309 | **`Universal`** (no-arg) | **16.66%** | — | 63.42% |
| Agent `coding/rec` | 192 | `Selective` / `Full` | **1.27%** / **0.44%** | — | — |
| Agent `search/rec` | 192 | `Selective` | **1.21%** (0 >10%) | — | — |
| Agent `code/plain` | 192 | `Selective` | **1.68%** | — | — |

*\*`grok` (`grok-4.7`) scores **2.38% WAPE (`+0.46%` bias)** on
`policy19/longform` and **3.50%** on `policy19/everyday` against live
`tocolo v2.1.0` (`grok.rs`).*

### Why `Universal` sits near the cross-model floor

When no model is supplied (`tokens(text)`), Tocolo Light uses the build-time
median of 10 frontier families (`Profile::Universal`). Because real tokenizers
such as `cl100k`, `o200k`, `gemma4`, and `qwen3` inherently disagree by 20–40%
on CJK, emoji, and code, the theoretical single-number cross-model Oracle floor
on `policy19/everyday` is ~8.0%. `Universal` achieves **8.85% WAPE** (within
0.85% of the Oracle floor and nearly **4× more accurate** than `chars / 4`).

## Individual-Text Risk & Hard Limits

Aggregate WAPE does not bound every single prompt. Adversarial strings, unusual
delimiters, or short mixed-script inputs can miss by a larger relative margin.
For strict billing or hard context-limit enforcement, use full Tocolo with an
exact tokenizer (or reserve a safety margin / use `tokens_range`).

## Chat & Multimodal Accounting

- **Chat framing** (`chat_tokens`): sums per-message role/content/name estimates
  plus documented family framing tokens (`per_message`, `per_name`,
  `reply_primer`). Hidden provider system prompts and JSON tool schemas are
  excluded unless counted explicitly.
- **Multimodal metadata** (`media::Profile` / `MediaEstimator`): exact integer
  arithmetic matching provider image-tile, audio-frame, and video-frame rules
  with zero approximation error against the documented formulas. See
  [media.md](media.md).

## Legacy `v1` Baseline

The archived first-generation `v1` engine (`tocolo_light::v1`, `--v1`,
`V1Estimator`, `~348 KiB` WASM) scored **5.22% WAPE** (`Balanced`) on the
6,082-text multilingual XQuAD/MT-Bench/HumanEval panel and **5.66%** on Dolly
English (versus 36.16% and 17.33% for `chars / 4`). Historical `v1` raw tables
and dataset descriptions are preserved in
[research/accuracy.tsv](research/accuracy.tsv),
[research/datasets.json](research/datasets.json), and
[research/tokenx.md](research/tokenx.md).

See [v3.md](v3.md) for architecture details and [benchmarks.md](benchmarks.md)
for paired CPU timings.
