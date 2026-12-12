# Korean raw-text token counts

On December 11, 2026, Lexcount matched Hugging Face Tokenizers 0.22.2 on **2,560 of 2,560 checkpoint/input pairs**. Scalar and batch counts both passed. The [study data](../evidence/korean-tokenizers.json) preserves 128 distinct strings and 20 public checkpoint revisions. There are 19 distinct tokenizer files and 13 distinct count vectors on this sample. Matching counts alone cannot establish that two tokenizers are interchangeable.

This study uses the custom `hf_json` loader. It adds no catalog routes. The sample covers 15 generation or multimodal checkpoints and five embedding checkpoints. It tests raw text only. It does not measure token IDs, prompt templates, embedding prefixes, truncation, media processing or hosted billing.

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

## Priorities for catalog review

1. Review [A.X-K1](https://huggingface.co/skt/A.X-K1/blob/de35cff14d27295fd58f81d6876547e540177ad3/config.json) and [A.X-K2](https://huggingface.co/skt/A.X-K2/blob/52db6630c21d47cee9abdf126d121d4d3abefb33/config.json) together. Their tokenizer files are byte-identical, while the published position limits differ. Share the cached tokenizer and verify each request profile separately.
2. Evaluate [K-EXAONE 2.0](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B/tree/fec0c8dd25fdd20ffd09869d5af5277966d5523d) next. Its counts matched two older EXAONE snapshots across these cases despite different file digests. Test special markers and message formatting before reusing any route.
3. For embedding coverage, start with KURE v1, v2 and v3. They exercise Unigram, WordPiece and BPE respectively. Check query and document formatting and effective sequence limits for each version.

The recorded license and access fields are snapshot metadata. Review the checkpoint terms before any packaging decision.
