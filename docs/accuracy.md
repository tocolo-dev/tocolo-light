# Accuracy of Token Estimates

Tocolo Light reports token-weighted absolute percentage error (**WAPE**): the
sum of absolute token count errors divided by the sum of reference tokens across
all evaluated text/profile pairs. Overcounts and undercounts do not cancel.

All headline measurements below evaluate the **unified default engine
(`tocolo-light-v3`, `TLV3` v5)** against pinned local `tocolo v2.1.0`
references. Exact local tokenizers (**19 families**) and closed-source
API-calibrated proxies (**7 families**, evaluated against the frozen `v2`
reference labels) are reported in separate columns, and all `policy19`,
`shapes`, `confirm`, and blind `fresh` panels were excluded from calibration.

## Unified Engine (`tocolo-light-v3`, `TLV3` v5 Default)

All **26/26 families** stay below **5% WAPE** on `policy19/everyday` (`19/19`
exact + `7/7` proxies), and all **19/19** exact families stay below **3.15%
WAPE** on `policy19/longform`:

| Panel / Workload | Texts | Mode | Exact 19 WAPE | Proxy 7 WAPE | All 26 WAPE | `chars / 4` WAPE |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `policy19/everyday` | 13,169 | **`Selective`** (default) | **2.59%** (max 3.00%, 19/19 ≤5%) | **2.52%** (max 3.66%, 7/7 ≤5%) | **2.57%** | 34.20% |
| `policy19/everyday` | 13,169 | **`Universal`** (no-arg) | **7.56%** | **12.27%** | **8.89%** | 34.20% |
| `policy19/longform` | 309 | **`Selective`** (default) | **1.90%** (max 3.10%, 19/19 ≤5%) | **1.96%**\* | **1.91%** | 63.42% |
| `policy19/longform` | 309 | **`Universal`** (no-arg) | **16.67%** | — | **16.76%** | 63.42% |
| `challenge10` (hard multilingual/code) | 24,275 | **`Selective`** (default) | **2.87%** (max **4.97%**, **19/19 ≤5%**) | **3.88%** (max 5.26%) | — | 54.61% |
| `documents17` | 832 | **`Selective`** (default) | **2.22%** (max 2.67%, 19/19 ≤5%) | **2.19%** (max 4.38%, 7/7 ≤5%) | — | 34.43% |
| `field14` | 42,343 | **`Selective`** (default) | **2.76%** (max 3.02%, 19/19 ≤5%) | **2.75%** (max 3.41%, 7/7 ≤5%) | — | — |
| `read18` | 6,866 | **`Selective`** (default) | **2.00%** (max 3.34%, 19/19 ≤5%) | **2.33%** | — | 66.87% |
| `confirm16` | 2,601 | **`Selective`** (default) | **3.29%** (max 3.79%, 19/19 ≤5%) | **3.52%** | — | — |
| `separators20` (delimiter stress) | 4,388 | **`Selective`** (default) | **8.05%** (max 14.50%) | **6.30%** | — | — |

*\*Proxy 7 rows in the table above use the frozen `v2` `labels.tsv` reference
snapshot (`grok` is `6.19%` against the Dec 16 snapshot, and `2.38%` / `7/7 ≤5%`
against live `tocolo v2.1.0` after its Dec 19 `grok.rs` CJK/code update).*

### Long-Context Agent Transcripts (Exact 19 Families)

| Agent Suite | Mode | WAPE | Bias | `>5%` Misses (`u5`) | `>10%` Misses (`u10`) | `FF@5%` (`ovf5`) | `FR@0%` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Blind `fresh`** (`138` histories, `2,622` obs) | **`Selective`** | **1.377%** | `+0.649%` | **29** (`7`) | **0** (`0`) | **0** (`0`) | **56** |
| **Blind `fresh`** (`138` histories, `2,622` obs) | `Balanced` | **1.157%** | `+0.533%` | **35** (`8`) | **0** (`0`) | **0** (`0`) | **84** |
| **Blind `fresh`** (`138` histories, `2,622` obs) | `Full` | **1.002%** | `+0.525%` | **5** (`1`) | **0** (`0`) | **0** (`0`) | **56** |
| `shapes` (`928` histories, `17,632` obs) | **`Selective`** | **1.330%** | `+0.448%` | **343** (`106`) | **11** (`2`) | **0** (`0`) | **423** |
| `shapes` (`928` histories, `17,632` obs) | `Full` | **1.048%** | `+0.435%` | **241** (`67`) | **3** (`1`) | **0** (`0`) | **351** |
| `confirm` (`1,536` histories, `29,184` obs) | **`Selective`** | **1.332%** | `-0.041%` | **490** (`180`) | **4** (`0`) | **0** (`0`) | **651** |
| `confirm` (`1,536` histories, `29,184` obs) | `Balanced` | **1.253%** | `-0.072%` | **421** (`164`) | **0** (`0`) | **0** (`0`) | **636** |
| `confirm` (`1,536` histories, `29,184` obs) | `Full` | **1.031%** | `-0.086%` | **276** (`112`) | **1** (`0`) | **0** (`0`) | **520** |

The blind `fresh` suite was evaluated after freezing `TLV3` v5 (`f0ada11`) and
re-verified after fixing the swapped `mistral-legacy`/`kimi` `has_spans` flags
in `lab/train_v3.rs`. Upgrading from `TLV3` v4 (`6ddcd2a`) cut `>5%` misses by
**65.1%** on `fresh`, **56.2%** on `shapes`, and **67.7%** on `confirm`
(`>10%` misses down **52.2%** on `shapes` and **89.5%** on `confirm`), while
driving 5%-margin false fits (`FF@5%`) to **0** across all three suites.

### Why `Universal` sits near the cross-model floor

When no model is supplied (`tokens(text)`), Tocolo Light uses the build-time
median of 10 frontier families (`Profile::Universal`). Because real tokenizers
such as `cl100k`, `o200k`, `gemma4`, and `qwen3` inherently disagree by 20–40%
on CJK, emoji, and code, the theoretical single-number cross-model Oracle floor
on `policy19/everyday` is ~8.0% across all 26 families. `Universal` achieves
**7.56% WAPE** on the 19 exact families (**8.89%** across all 26 families —
within ~0.89% of the Oracle floor and nearly **4× more accurate** than
`chars / 4`), while running on a single `192 KiB` L2 core (`311.1 KiB` raw /
`192.3 KiB` gz9 edge WASM).

## Budget Decisions, `tokens_range`, & Hard Limits

Aggregate WAPE does not bound every single prompt. Adversarial strings, unusual
delimiters (`separators20`), or short mixed-script inputs can miss by a larger
relative margin:

- **Hard limits & billing**: Use full Tocolo with a supported exact tokenizer
  whenever an over-budget request has a material consequence.
- **Empirical safety-margin gating**: Across seven simulated context caps
  (`8K..512K`) on `fresh`, `shapes`, and `confirm` (`49,438` exact-19
  evaluations), rechecking `Selective` estimates that fall within **5%** of the
  cap left **0 false fits** (`FF@5% = 0`, `ovf5 = 0`). Treat this as an
  empirical operating point, not a mathematical guarantee.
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
