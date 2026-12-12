# Model coverage priorities

Reviewed December 11, 2026 against the [model inventory](../models.md), [Artificial Analysis releases](https://artificialanalysis.ai/models/releases) and [models.dev](https://models.dev/). This is a dated review of specific candidates. Rank reflects the cost of a wrong count, availability of public evidence and effort to maintain each route. No hosted calls were made.

## December release check

The 13 December entries visible on Artificial Analysis at review time fall into three groups. Each model counts once regardless of effort setting, provider or gateway spelling.

| Evidence available in Lexcount | Models |
| --- | --- |
| Exact raw checkpoint counts with the installed artifact | Amazon Ergo, Qwen4 35B A3B |
| Estimate only | GPT-6.3 Astra, MiniMax M4, GLM-5.4 |
| No specific entry verified | [Nex N3-Flash-Preview](https://artificialanalysis.ai/models/nex-n3-flash-preview), [Beam 2.0 pre-RL](https://artificialanalysis.ai/models/reflection-beam-2-0-pre-rl-checkpoint), [MAI Code 2.1](https://artificialanalysis.ai/models/mai-code-2-1), Nanbeige4.3-3B, [Muse Ember 1.1](https://artificialanalysis.ai/models/muse-ember-1-1), Solar Mini 4.5, Ling 3.2 Flash, MiniCPM5-15B-A2.5B |

Checkpoint coverage applies specifically to `Amazon-FMR/Ergo` and `Qwen/Qwen4-35B-A3B`. The corresponding hosted routes can preprocess input differently. The existing `meta/muse-ember` profile does not establish parity with Ember 1.1. Release month on an external leaderboard may differ from a catalog or provider release date.

## Ranked next wave

1. **Measure error on existing high-use routes.** Start with `gpt-6.3-astra`, which uses the generic text proxy. Keep [MiniMax M4 and GLM-5.4](../../data/text_mappings.json) on their measured estimates. Seek public usage records that isolate plain text, separate message framing from content, and withhold whole sources for evaluation. Include Korean and decomposed text. Report undercounts near context limits as well as average error.
2. **Promote the four public candidates below after reviewing their defaults.** The two Ling tokenizers already match cached bytes. A dedicated origin pin still matters for provenance. Test each model's own special tokens and maximum input before registering it.
3. **Expand Korean coverage beyond raw text.** Start with the two A.X templates and KURE-v3 query and passage prefixes. Preserve the [KURE-v2 uncertainty](korean-tokenizers.md#embedding-limits) until query expansion and document truncation have separate fixtures. The [EXAONE 4.5](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B) and [HyperCLOVA X Think](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-32B) tokenizers passed the [Korean raw study](korean-tokenizers.md). Review image grids and marker counts independently before adding vision claims.
4. **Keep hosted versions distinct.** [Solar Mini 4.5](https://console.upstage.ai/docs/models/solar-mini-4-5) routes through the dated ID `solar-mini-4-5-261203`. Public evidence for Solar Open2 does not establish its tokenizer. For that route, [KT Mi:dm K 3.0 Pro](https://artificialanalysis.ai/models/midm-k-3-0-pro) and Ember 1.1, first establish the returned version and obtain a tokenizer or public counts. Do not inherit counts from a previous model by name.
5. **Evaluate speech separately.** Use the [speech recognition leaderboard](https://artificialanalysis.ai/speech-to-text/non-streaming/) to prioritize candidates such as MAI-Transcribe. Require documented input units or an independently testable processor. Benchmark latency, word error rate and hourly prices cannot determine the number of audio tokens.

## Public tokenizer probes

The [verification corpus](../../scripts/verification/oracles.py) supplied 249 strings per model with seed 612455. Each linked revision's `tokenizer.json` passed **249/249** raw counts on each of the default and optional Hugging Face builds via the custom `hf_json` loader. The reference used Hugging Face Tokenizers 0.22.2 with no padding, truncation or automatic special tokens. The two builds checked the same inputs. These are candidate measurements, with no catalog or pricing entry implied.

| Revision | Tokenizer SHA-256 | Next check |
| --- | --- | --- |
| [Ling 3.2 Flash](https://huggingface.co/inclusionAI/Ling-3.2-flash/tree/e3042e5f03c61d012b1574a0956bb03b16f464fc) | `e4089d45b9ad65634649f4d15733bd7c50cff78b8e2b42dbc150f2d60bebe050` | Shares bytes with Ling 3.2 Air. Verify image and video processing separately. |
| [LingSante 3.1 Flash](https://huggingface.co/inclusionAI/LingSante-3.1-flash/tree/7a6274439e29a425e62f0189dee2b4068ced0301) | `40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60` | Shares bytes with Ling 3.0 and 3.1 Flash. Check its own prompt format. |
| [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12) | `1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f` | Compare the companion SentencePiece model with tokenizer JSON on special markers. |
| [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/tree/7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6) | `3e065a558a034185fe299917b398685c1facd0169a9eea1e629eb30c171fed81` | Verify default prompt formatting and any thinking-mode differences. |

## Protect existing routes during refresh

A full [catalog rebuild](../../scripts/build_catalog.py) from the [models.dev API](https://models.dev/api.json) snapshot with SHA-256 `7378fa121c3a6cf2c91870f2404d0119ca5e3581aa6d57fab97c2a5f2f3fbe30` differed from the shipped baseline `c4973d3` on 25 existing model records and three price records, ignoring JSON key order. Examples include lost image and PDF capabilities on dated GPT-4o models, missing audio rules on Gemini aliases and an added vision rule on Qwen3.8-2.4T-A95B. Keep these differences out of unrelated additions. With both versions rebuilt from that same snapshot in isolated directories, the Korean change added exactly twelve IDs and changed no existing model or price.

Use the [metadata review workflow](../../verification/README.md#reviewing-model-changes) and inspect proposed changes before refreshing. Add a regression that compares reviewed per-model operations across rebuilds. Move confirmed exceptions into versioned generator inputs so they survive fresh snapshots. Keep missing upstream fields distinct from intentional capability removals.
