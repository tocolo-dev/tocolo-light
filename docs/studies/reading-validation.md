# One text input across 18 model routes

Lexcount 1.20.0 compares local counts with 1,800 published question-level usage records. All 18 routes received the same 50 English and 50 Japanese reading prompts. Each prompt contains a question and one or more translated chapters of the same novel. The scorer checks the chapter selection, the upstream prompt builders, and the reconstructed UTF-8 bytes at the recording commit for each model and language. Per-prompt hashes, raw counts, reported usage and error metrics are available for independent comparison. The benchmark sums usage across retries following an empty answer. Individual attempt counts are unavailable. [Public benchmark](https://github.com/7shi/bou-thakuranir_haat/tree/cbeeb7664c701fd4b93938d2ba5fc59fbf5c5bc2/qa-eval) · [Numerical results](../evidence/reading-prompt-results.json) · [Replay script](../../scripts/eval/score_reading_prompts.py)

## Complete single-user requests

| Model or API route measured | Exact matches in English | Exact matches in Japanese | Interpretation |
| --- | ---: | ---: | --- |
| GPT-6 Astra, Sol, Luna and GPT-6.1 Sol, Terra | 50/50 each | 50/50 each | Published usage equals the bundled raw estimate plus six. |
| MiniMax M4 on OpenRouter | 50/50 | 50/50 | The M3-family tokenizer with the 198-token frame measured on MiniMax’s first-party API predicts every total. |
| Amazon Ergo 1.0 on OpenRouter | 41/50 | 48/50 | Amazon’s default checkpoint template predicts 89 totals. The remaining 11 exceed the prediction by 18 tokens each. |
| Gemini 4 Argon, Carbon, Hydrogen | 0/50 each | 0/50 each | Applying the Vertex profile to these Google recordings gives mean absolute errors of 22–35 tokens in English and 149–156 in Japanese. |

For Ergo, the full checkpoint template inserts Amazon's default system message, the user role and an assistant generation prefix. Three separately pinned checkpoints ship the same template and tokenizer. Their local single-user results are exact for that configuration. The three Bedrock IDs use this rendering as an estimate. The gateway recordings here do not measure Bedrock. [Checkpoint template](https://huggingface.co/Amazon-FMR/Ergo/blob/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/chat_template.jinja) · [Template parity results](../evidence/user-message-results.json)

The previous generic raw counter also uses o200k_base. On these GPT prompts, adding the measured six-token frame accounts for the improvement in complete-request accuracy. The measurements establish agreement on the tested inputs and leave the proprietary vocabulary unverified. Seven GPT routes support the six-token Responses profile. GPT-6.2 Sol and Astra have separate arithmetic receipts, and GPT-6.2 Sol also has Korean document receipts. Neither 6.2 route appears in this bilingual dataset. Gemini 4 Neon has a raw comparison only. The Grok runs in this archive omit input usage. These results measure one book, two languages and the recorded request configuration. Tools, system messages, multi-turn history, code and other languages need their own evidence. [Other GPT measurements](frontier-validation.md) · [Gemini vocabulary and Vertex measurements](gemini4-and-qwen.md)

## Additional gateway measurements

The table gives reported input usage minus the local raw count for each prompt. A constant difference across prompts supports the tokenizer mapping on these texts. Its cause can depend on the gateway, model revision or chat template.

| OpenRouter model | Difference over 100 prompts |
| --- | --- |
| MiniMax M3.1 Flash (free) | +202 on all 100 |
| Baidu ERNIE 5.5 Flash Preview (free) | +25 on all 100 |
| NVIDIA Nemotron 3.5 Super VL (free) | +16 on all 100 |
| Tencent Hy4 and Hy4 Flash | +21 on all 100 for each route |
| Thinking Machines Inkling 2 Small | +15 on all 100 |
| DeepSeek V4.1 Flash 1017 | +4 on 74 prompts, +30 on 26 |

## MiniMax first-party measurements

MiniMax published ten repetitions of 102 requests for each of five models. Grouping complete payloads by content, with only the model field omitted, produces 101 distinct M4 requests. Every repeat of an identical M4 request had the same input total. Each M4 result exceeded its M3.1 Flash counterpart by 55 tokens, including requests with tools and previous turns. Two of the 101 requests have a single user text and no extra fields. The local tokenizer counts nine raw tokens for each. MiniMax reported 207 for M4 and 152 for M3.1 Flash on each repetition. Lexcount uses the resulting 198-token frame only for M4 single-user chat. The 100 separate OpenRouter prompts above test that frame independently. The M3.1 Flash overhead differs between these sources. [MiniMax verification archive](https://github.com/MiniMax-AI/MiniMax-Provider-Verifier/tree/a257b11aa77739a3ff046c49299359f13ac9f02b/output-dir) · [Comparison by model](../evidence/minimax-verifier-results.json)

## Reproduce

Build the release library, set `LEXCOUNT_LIBRARY` to its absolute path and install the tokenizers for the routes in the two replay scripts using `scripts/fetch_tokenizer.py`. Keep full Git history for the reading benchmark. Both scripts read recorded usage locally. Only the resulting counts, hashes and summary statistics are stored here.

```sh
git clone https://github.com/7shi/bou-thakuranir_haat.git reading
git clone https://github.com/MiniMax-AI/MiniMax-Provider-Verifier.git minimax
python3 scripts/eval/score_reading_prompts.py --repo reading --cache ./tokenizers --output reading.json
python3 scripts/eval/score_minimax_verifier.py --repo minimax --cache ./tokenizers --output minimax.json
```

## Workload calibration for Gemini

The four Gemini 4 routes reported the same total on 98/100 prompts. The two exceptions differed by 697 tokens. The archive aggregates attempts, so those differences cannot be attributed to a particular tokenizer or retry. On this workload, Gemma 4 31B and Gemma 3 returned identical raw estimates for all the tested texts in the independent local comparison. [Prompt-level receipts](../evidence/reading-prompt-results.json) · [Chapter split, competing tokenizers and calibrated results](../evidence/gemini-reading-results.json)

We fit complete-message profiles on the 17 questions that used only chapters 1–18. We tested them on 19 questions that used only later chapters. Fourteen questions spanning the boundary were excluded per language to prevent chapter reuse. We fit English and Japanese separately. Each profile scales the complete local message count by the ratio of observed to local training tokens and rounds up. The package verifies both the model and the counting method. [Scorer and profile fitting](../../scripts/eval/score_gemini_reading.py)

| Reading holdout | Mean absolute error with the default estimate | Mean absolute error with the fitted profile |
| --- | ---: | ---: |
| English, each of Argon, Carbon and Hydrogen | 21.9 tokens | 6.3 tokens |
| Japanese, Carbon and Hydrogen | 147.5 tokens | 8.1 tokens |
| Japanese, Argon | 163.8 tokens | 44.7 tokens |

On 24 separate short Hydrogen content probes, the default profile matched 18 totals exactly. The English reading calibration matched 15, and the Japanese reading calibration matched four. The default mean absolute error was 0.29 tokens versus 2.21 under the Japanese calibration. Lexcount keeps the default; callers can select a profile for a comparable workload. [Upstream Hydrogen probes](https://github.com/can1357/oh-my-pi/blob/b086cbe7e3c902ecc0a1f810cc3fe58346e98292/crates/natives/fixtures/gemini4-hydrogen.json)

The committed report contains ready-to-use profiles for the measured chapter-reading workload. Supply the appropriate token cache. The returned method includes `+workload_calibration`. Rust exposes `Counter::calibrated_user_message`, and Node accepts the profile as the second argument to `userMessage`.

```python
import json
from pathlib import Path
from lexcount import Counter

report = json.loads(Path("docs/evidence/gemini-reading-results.json").read_text())
profile = report["languages"]["ja"]["user_message"]["carbon"]["profile"]
with Counter("gemini-4-carbon", cache="./tokenizers") as model:
    count = model.user_message(Path("reading-prompt.txt").read_text(), profile)
```

For a new workload, fit a profile with recorded complete input totals in two JSONL files containing `text` and `tokens`. Keep the holdout independent. The tool reports errors for both the default and fitted profiles. To replay the published experiment, use the reading checkout above and provision each model listed in the scorer.

```sh
python3 scripts/calibrate.py gemini-4-carbon train.jsonl holdout.jsonl --cache ./tokenizers --user-message
python3 scripts/eval/score_gemini_reading.py --repo reading --cache ./tokenizers --sources ./sources --fetch --output gemini-reading.json
```
