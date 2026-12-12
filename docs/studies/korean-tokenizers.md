# Korean raw-text token counts

On December 11, 2026, Lexcount matched Hugging Face Tokenizers 0.22.2 on **2,560 of 2,560 checkpoint/input pairs**. Scalar and batch counts both passed. The [study data](../evidence/korean-tokenizers.json) preserves 128 distinct strings and 20 public checkpoint revisions. There are 19 distinct tokenizer files and 13 distinct count vectors on this sample. Matching counts alone cannot establish that two tokenizers are interchangeable.

The original study used the custom `hf_json` loader on 15 generation or multimodal checkpoints and five embedding checkpoints. Twelve now have [catalog entries](../models.md) with dedicated artifact pins. All 1,536 corresponding raw counts also matched through strict catalog lookup in the default and optional Hugging Face builds. The other eight checkpoints remain study subjects. These results cover raw text only. They do not establish token ID, template, media or hosted billing parity.

## Why normalization matters

The first greeting is `안녕하세요, 만나서 반갑습니다!`. Its Unicode NFD form decomposes the Hangul syllables. The two strings can look identical while occupying very different budgets.

| Checkpoint | Original | NFD |
| --- | ---: | ---: |
| skt/A.X-K2 | 5 | 5 |
| skt/A.X-4.0 | 5 | 81 |
| LGAI-EXAONE/K-EXAONE-2.0-750B-A37B | 6 | 6 |
| upstage/Solar-Open2-250B | 6 | 63 |
| nlpai-lab/KURE-v3 | 11 | 98 |

Count the string that will actually be sent. Normalizing only before counting can materially understate the input. A small count can also reflect unknown tokens, so these results should not be used to rank language quality.

## Reproduce offline

Use Python with the verification environment's `tokenizers==0.22.2` and a local FFI build. Keep the optional `hf-tokenizers` feature disabled to compare independent engines. For each `checkpoints` entry, the public source is `https://huggingface.co/{model}/resolve/{revision}/tokenizer.json`. Supply those files under `<assets>/<org>_<model>/tokenizer.json`, for example `target/quality/kr/skt_A.X-K2/tokenizer.json`. Only the tokenizer JSON files are needed. The verifier performs no downloads and runs no model code.

```sh
cargo build --locked --release --lib --features ffi,parallel
PYTHONPATH=bindings/python python3 scripts/eval/verify_korean_tokenizers.py \
  --assets target/quality/kr --library target/release/liblexcount.dylib
```

On Linux use `target/release/liblexcount.so`. The [verifier](../../scripts/eval/verify_korean_tokenizers.py) checks each file's length and SHA-256 before giving the same bytes to both engines. Reference counts exclude automatic special tokens, padding and truncation. The 16 hand-written cases include modern and historical jamo, mixed scripts, spacing, emoji and invisible characters. Six NFD variants and 106 seeded combinations complete the frozen corpus. The input and reference count digests cover the ordered arrays in compact UTF-8 JSON with non-ASCII characters unescaped.

## Catalog usage

Fetch a reviewed tokenizer once, then count offline using its exact ID. A missing cache entry fails when `exact_text` is enabled. The generic fallback available in non-strict mode is an estimate.

```sh
python3 scripts/fetch_tokenizer.py skt/A.X-K2 --cache ./tokenizers
```

```python
from lexcount import Counter

with Counter("skt/A.X-K2", cache="./tokenizers", exact_text=True) as counter:
    assert counter.text("안녕하세요, 만나서 반갑습니다!")["tokens"] == 5
```

### Generation windows

The links identify the exact configuration supplying `max_position_embeddings`. These windows include reserved output. Count any prompt framing and other text actually passed to the model. No hosted rates, separate output caps or automatic chat templates are assigned here.

| Checkpoint | Context positions |
| --- | ---: |
| [`skt/A.X-K1`](https://huggingface.co/skt/A.X-K1/blob/de35cff14d27295fd58f81d6876547e540177ad3/config.json) | 131,072 |
| [`skt/A.X-K2`](https://huggingface.co/skt/A.X-K2/blob/52db6630c21d47cee9abdf126d121d4d3abefb33/config.json) | 262,144 |
| [`LGAI-EXAONE/K-EXAONE-236B-A23B`](https://huggingface.co/LGAI-EXAONE/K-EXAONE-236B-A23B/blob/61e6d578eb102b578e5704e2916ac841df9eca0a/config.json) | 262,144 |
| [`LGAI-EXAONE/K-EXAONE-2.0-750B-A37B`](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B/blob/fec0c8dd25fdd20ffd09869d5af5277966d5523d/config.json) | 262,144 |
| [`upstage/Solar-Open-100B`](https://huggingface.co/upstage/Solar-Open-100B/blob/1f591439b14055004d1a5d1a975608953a022fea/config.json) | 131,072 |
| [`upstage/Solar-Open2-250B`](https://huggingface.co/upstage/Solar-Open2-250B/blob/9190fbe63a2ad8e17fc766ccceb36de7c66f004b/config.json) | 1,048,576 |
| [`kakaocorp/kanana-2-30b-a3b-instruct-2601`](https://huggingface.co/kakaocorp/kanana-2-30b-a3b-instruct-2601/blob/4a781fe5027da4af8d8208cb21bc5108b913bb62/config.json) | 32,768 |
| [`kakaocorp/kanana-2-3b-instruct`](https://huggingface.co/kakaocorp/kanana-2-3b-instruct/blob/6a5d7889964c4c590299d16e309eabab1f73f8a9/config.json) | 32,768 |

A.X-K1 and K2 use identical tokenizer bytes but different contexts. The [A.X-K2 card](https://huggingface.co/skt/A.X-K2/tree/52db6630c21d47cee9abdf126d121d4d3abefb33) specifies 256K with YaRN scaling. Check deployments that disable scaling. The catalog records only dates explicitly identified as weight releases in the reviewed cards, January 15, 2026 for [Kanana 30B 2601](https://huggingface.co/kakaocorp/kanana-2-30b-a3b-instruct-2601/blob/4a781fe5027da4af8d8208cb21bc5108b913bb62/README.md) and July 27, 2026 for [Kanana 3B](https://huggingface.co/kakaocorp/kanana-2-3b-instruct/blob/6a5d7889964c4c590299d16e309eabab1f73f8a9/README.md). Repository creation, training cutoffs and snapshot dates serve different purposes.

### Embedding limits

Count a single input with the exact query or document prefix used by the application. The canonical embedding profile estimates the request and reports no chat framing. A raw tokenizer can be exact even if the server adds instructions. Do not count the reserved special tokens again against the raw input budget.

| Checkpoint | Context | Maximum raw input | Basis |
| --- | ---: | ---: | --- |
| [`nlpai-lab/KURE-v3`](https://huggingface.co/nlpai-lab/KURE-v3/blob/5b0494e801cd5cc21234012df1b83cfdb42b2065/README.md) | 8,192 | 8,192 | The standalone tokenizer adds no automatic special tokens. Include the [query or passage prefix](https://huggingface.co/nlpai-lab/KURE-v3/blob/5b0494e801cd5cc21234012df1b83cfdb42b2065/config_sentence_transformers.json) for retrieval. |
| [`nlpai-lab/KURE-v2`](https://huggingface.co/nlpai-lab/KURE-v2/blob/ff13f397c01e74eb5eb849b41ebd52c275fcb7c5/README.md) | Unknown | Unknown | The card describes 8,192-token documents and 64-token query expansion. The [sentence encoder](https://huggingface.co/nlpai-lab/KURE-v2/blob/ff13f397c01e74eb5eb849b41ebd52c275fcb7c5/sentence_bert_config.json) declares 8,191 and the [tokenizer](https://huggingface.co/nlpai-lab/KURE-v2/blob/ff13f397c01e74eb5eb849b41ebd52c275fcb7c5/tokenizer_config.json) declares 255. Supply a deployment-specific limit. |
| [`nlpai-lab/KURE-v1`](https://huggingface.co/nlpai-lab/KURE-v1/blob/713cb98d202144a8b153da9fe023a4304a7fd097/sentence_bert_config.json) | 8,192 | 8,190 | Reserve two positions for `<s>` and `</s>`. |
| [`dragonkue/BGE-m3-ko`](https://huggingface.co/dragonkue/BGE-m3-ko/blob/7074d66aa46562342193ca4feb3d89bf9dad71b4/README.md) | 8,192 | 8,190 | The card and [sentence encoder](https://huggingface.co/dragonkue/BGE-m3-ko/blob/7074d66aa46562342193ca4feb3d89bf9dad71b4/sentence_bert_config.json) allow 8,192, including two special tokens. The standalone [tokenizer](https://huggingface.co/dragonkue/BGE-m3-ko/blob/7074d66aa46562342193ca4feb3d89bf9dad71b4/tokenizer_config.json) defaults to 1,024. Check which truncation settings the application uses. |

With truncation disabled, each repetition of ` 서울` encodes to one raw token on these four checkpoints. At the raw limit and one token above it, the tests check both counts and context decisions. The KURE-v2 profile keeps the fit decision unknown.

### Catalog regression tests

With all twelve pins in a digest-named cache, run the [catalog suite](../../tests/korean.rs) against both builds. These tests reuse the archived reference count hashes, so the other eight snapshots and the Python reference engine are optional for this step.

```sh
LEXCOUNT_TEST_CACHE=./tokenizers cargo test --locked --release --features parallel --test korean -- --include-ignored
LEXCOUNT_TEST_CACHE=./tokenizers cargo test --locked --release --features parallel,hf-tokenizers --test korean -- --include-ignored
```

[Artifact licenses and hashes](../../data/artifacts.json) reflect the upstream snapshots. Review checkpoint terms before redistributing assets. See [coverage gaps](model-gaps.md) for follow-up work.
