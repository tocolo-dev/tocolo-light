# Korean raw-text token counts

[한국어 사용 가이드](../i18n/korean.md) · [Korean study inputs, tokenizer hashes and count digests](../evidence/korean-tokenizers.json)

On December 12, 2026, Tocolo matched the published tokenizer files on **6,656 of 6,656 checkpoint/input pairs** in both scalar and batch mode. We tested 128 strings on 52 catalog IDs with Hugging Face Tokenizers 0.22.2, 0.23.2 and 0.23.3. The versions repeat the same cases. The IDs share 39 distinct files and produce 21 distinct count vectors on this corpus. Identical counts alone cannot establish that two tokenizers are interchangeable.

This study covers 33 generation and reasoning models, 15 embeddings, three rerankers and one decision model. The original 20-checkpoint set remains replayable separately. The [jhgan maintainer](https://huggingface.co/jhgan/ko-sroberta-multitask/discussions/13) clarified the CC BY-SA 4.0 terms. Other files have their own [artifact licenses](../../data/artifacts.json), including the [Kanana Open License](https://huggingface.co/kakaocorp/kanana-2-3b-embedding/blob/2c85dbe61af8ff033d2c9d46a686c665153069aa/LICENSE). No tokenizers from these repositories are included with Tocolo.

- [Kanana 2 O 1.3B](https://huggingface.co/kakaocorp/kanana-2-o-1.3b/tree/5112669c1f031c13c2e648c23fdaaa6e33ad88e3) has a 32,768-position window. The [media profile](../multimodal.md#kanana-2-o) estimates image and audio placeholders for a single user turn.
- [Kanana 2 V Decide](https://huggingface.co/kakaocorp/kanana-2-v-decide-3b-2611/blob/12820d654ed9789a0f7f48daeee1703c3483c464/README.md) scores candidates. Its published input limit is 20,480 positions. Pass the serialized scoring text to `text`. Tocolo rejects a chat request for this checkpoint.
- The two [embedding checkpoints](#embedding-limits) use the same raw tokenizer and one start marker.

[KT Mi:dm K 3.0 Pro](kt-midm.md) has a separate estimate based on public English prompt usage. Its Korean accuracy is unknown. It contributes no samples to these exact raw-file totals.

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

For example, the sentence `값이 꽤 올랐잖아요. 괜찮으세요?` changes from 8 to 44 raw tokens on Kanana 2 3B Embedding. On KURE-v2 it goes from 11 to 6. Four of those six IDs are unknowns, leaving just the two punctuation marks intact. On A.X-K2 both forms cost eight. See the [worked examples](../i18n/korean.md) for request and embedding counts.

The [release checks](../../scripts/verification/oracles.py) also cover 11,172 modern syllables, their 11,172 decompositions and 10,773 partially composed forms with a separate final consonant. They compare each relevant engine configuration with the same tokenizer bytes. A [second set of 32 prompts](../../tests/fixtures/korean_text.json) covers spacing, code, names, numbers, emoji and mixed scripts across pinned tokenizer configurations and selected bundled and estimated routes.

### Match the tokenizer your application uses

The raw reference is the exact published file with padding, truncation and automatic special tokens disabled. A framework can alter that pipeline when loading the checkpoint. In the initial 48-ID comparison, Transformers 5.23 loaded 44 without executing checkpoint Python. Eight of those 44 changed at least one of the 128 raw counts. An extended check that includes special markers found a ninth difference in `dragonkue/bge-reranker-v2-m3-ko`. A.X-4.0, A.X-4.0-Light, HyperCLOVA X Text 0.5B and Think 32B, KURE-v1 and the four dragonkue models were affected. For the new Motif 2 Instruct checkpoint the automatic GPT-2 wrapper changed 43 of the 128 study counts.

We also compared the full single-user templates for 31 Korean checkpoints. Transformers 5.23 loaded 26 of them with checkpoint code disabled. The configured backend agreed with every rendered count on the 128 prompts per model. Five raw files gave different results after automatic configuration.

| Checkpoint | Raw counts changed out of 128 | Single-user counts changed out of 128 |
| --- | ---: | ---: |
| A.X-4.0 and A.X-4.0-Light, each | 80 | 80 |
| HyperCLOVA X Text Instruct 0.5B | 77 | 77 |
| HyperCLOVA X Think 32B | 75 | 75 |
| Motif 2 Instruct | 43 | 59 |

The three EXAONE 3.5 models, Motif 2 Reasoning and Motif 3 could not be compared through that loader. They remain eligible for raw-file verification.

If the deployed pipeline uses a Hugging Face fast tokenizer, export the backend **after** configuration. Here `tokenizer` is the already configured object. Use the same settings when preparing the actual request. Avoid inserting a second beginning-of-sequence token when the rendered template includes one.

```python
from tocolo import Counter

def count_rendered(tokenizer, text):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False, add_generation_prompt=True,
    )
    backend = tokenizer.backend_tokenizer.to_str().encode("utf-8")
    with Counter.from_tokenizer_bytes("deployment", "hf_json", backend) as model:
        return model.text(prompt)["tokens"]
```

In a service, export the tokenizer and open the counter once per configuration. The exported backend does not contain every possible Python preprocessing step. Compare representative inputs with the production pipeline before relying on the total.

## Reproduce offline

Use one of the three Tokenizers versions above and the default Rust build. Populate a Tocolo cache with the [pinned tokenizer files](../../data/artifacts.json) first. The script checks file sizes and SHA-256 digests and never fetches a model. It can also replay just the original 20 checkpoints with `--assets` and a tree of `<org>_<model>/tokenizer.json` files instead of `--cache`.

```sh
cargo build --locked --release --lib --features ffi,parallel
PYTHONPATH=bindings/python python3 scripts/eval/verify_korean_tokenizers.py \
  --cache ./tokenizers --library target/release/libtocolo.dylib
```

On Linux use `target/release/libtocolo.so`. The [verifier](../../scripts/eval/verify_korean_tokenizers.py) checks each file's length and SHA-256 before giving the same bytes to both engines. Reference counts exclude automatic special tokens, padding and truncation. The 16 hand-written cases include modern and historical jamo, mixed scripts, spacing, emoji and invisible characters. Six NFD variants and 106 seeded combinations complete the frozen corpus. The input and reference count digests cover the ordered arrays in compact UTF-8 JSON with non-ASCII characters unescaped.

## Catalog usage

Fetch a reviewed tokenizer once, then count offline using its exact ID. A missing cache entry fails when `exact_text` is enabled. The generic fallback available in non-strict mode is an estimate.

```sh
python3 scripts/fetch_tokenizer.py skt/A.X-K2 --cache ./tokenizers
```

```python
from tocolo import Counter

with Counter("skt/A.X-K2", cache="./tokenizers", exact_text=True) as counter:
    assert counter.text("안녕하세요, 만나서 반갑습니다!")["tokens"] == 5
```

### Generation windows

The links identify the text configuration supplying `max_position_embeddings`, except where a lower model-card limit applies. These windows include reserved output. Count any prompt framing and other text actually passed to the model. See the [inventory](../models.md#single-user-prompts) for the subset with a verified prompt format. Check the deployment for output caps.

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
| [`LGAI-EXAONE/EXAONE-4.5-33B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.5-33B/blob/570aa4b15a4f45ba1133072b45f50198f6e3b4fd/config.json) | 262,144 |
| [`LGAI-EXAONE/EXAONE-4.0-32B`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B/blob/a1d54d1c148c30881ed27e035b650da489b51b92/config.json) | 131,072 |
| [`skt/A.X-4.0`](https://huggingface.co/skt/A.X-4.0/blob/a3393fd67bf09a34a85e66dfd2c2da61c4497b67/config.json) | 131,072 |
| [`naver-hyperclovax/HyperCLOVAX-SEED-Think-32B`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-32B/blob/3c2b6338613c4e5ede30788d868363125a262934/config.json) | 131,072 |
| [`naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B/blob/f1240321d60576b3917ad5a64e363f3555d1a4b8/config.json) | 8,192 |
| [`trillionlabs/TxGravity-30B-A5B-Open`](https://huggingface.co/trillionlabs/TxGravity-30B-A5B-Open/blob/e2c7df723a8ff6a9a55bade3f073b03f67d46e2a/README.md) | 8,192 |
| [`K-intelligence/Midm-2.0-Base-Instruct`](https://huggingface.co/K-intelligence/Midm-2.0-Base-Instruct/blob/35479c5fc9a18a5db7cc6dbadcf1db68db7beab0/config.json) | 32,768 |

For HyperCLOVA X Omni, the [card](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B/blob/f1240321d60576b3917ad5a64e363f3555d1a4b8/README.md) describes 32K, while the text configuration above declares 8,192 positions. For TxGravity, the [configuration](https://huggingface.co/trillionlabs/TxGravity-30B-A5B-Open/blob/e2c7df723a8ff6a9a55bade3f073b03f67d46e2a/config.json) has 131,072 positions but the card specifies 8,192 tokens. The catalog uses the lower figure for each. Vision and speech processing are outside these raw counts.

A.X-K1 and K2 use identical tokenizer bytes but different contexts. The [A.X-K2 card](https://huggingface.co/skt/A.X-K2/tree/52db6630c21d47cee9abdf126d121d4d3abefb33) specifies 256K with YaRN scaling. Check deployments that disable scaling. Two examples of explicit Kanana weight release dates are January 15, 2026 for [Kanana 30B 2601](https://huggingface.co/kakaocorp/kanana-2-30b-a3b-instruct-2601/blob/4a781fe5027da4af8d8208cb21bc5108b913bb62/README.md) and July 27, 2026 for [Kanana 3B](https://huggingface.co/kakaocorp/kanana-2-3b-instruct/blob/6a5d7889964c4c590299d16e309eabab1f73f8a9/README.md). Repository creation, training cutoffs and snapshot dates serve different purposes.

For [Tri-21B-Think](https://huggingface.co/trillionlabs/Tri-21B-Think/blob/301724769f88cd71f0207f44d021178217a77ad6/README.md#L45) use 32,768 by default. The 262,144-token example uses YaRN. [Motif 2 Instruct](https://huggingface.co/Motif-Technologies/Motif-2-12.7B-Instruct/blob/110289b97f7e85311262608a0e454cdc5faf20fa/README.md#L118) uses 32,768. [Motif 2 Reasoning](https://huggingface.co/Motif-Technologies/Motif-2-12.7B-Reasoning/blob/02d060835415f43d57dc6bee72b1e2779d8e57e5/README.md#L51) uses the basic serving example's 65,536, with 131,072 available in the extended configuration. The scalar prompt profiles target the saved templates and raw tokenizers. A loader that rejects a legacy config or substitutes a tokenizer needs separate verification.

For Tri, call `apply_chat_template(..., tokenize=True)` or encode the rendered string with `add_special_tokens=False`. The two-step path with default special tokens adds one position (ID 100256) after rendering. The pinned [tokenizer post-processor](https://huggingface.co/trillionlabs/Tri-21B-Think/blob/301724769f88cd71f0207f44d021178217a77ad6/tokenizer.json) and model configuration differ on the start token ID.

### Motif-3

A separate check of [Motif-3](https://huggingface.co/Motif-Technologies/Motif-3/tree/2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a) gave 6 tokens for the original greeting and 45 for its NFD form. The [configuration](https://huggingface.co/Motif-Technologies/Motif-3/blob/2ed2ed5cfabffa10fdabb2fc0d0288f8e6de893a/config.json) sets a 262,144-position context window. This is a raw checkpoint comparison. Hosted prompt framing can differ.

The vocabulary omits 16 C0 controls. The processor removes them after splitting the input. For example, `U+0001` alone costs zero tokens. Between two exclamation marks, it leaves a single merged token. Between `a` and `b`, it leaves two tokens because the original input split into two pieces. Tocolo declines byte spans when omitted controls would make them ambiguous.

### Embedding limits

Count a single input with the exact query or document prefix used by the application. The canonical embedding profile includes the pinned single-sequence markers in the request total. A raw tokenizer can be exact even if the server adds instructions. Keep raw and [processed limits](../multimodal.md#short-text-windows) separate.

| Checkpoint | Context | Maximum raw input | Basis |
| --- | ---: | ---: | --- |
| [`NGA-KR/ko-embed-midm`](https://huggingface.co/NGA-KR/ko-embed-midm/tree/6372c063f30e4705d4863ffb8ca4b23cd0176388) | 512 | 512 | The published inference limit includes the query instruction. Disable the serialized tokenizer's 256-token training truncation when counting. |
| Kanana 2 Embedding [1.3B](https://huggingface.co/kakaocorp/kanana-2-1.3b-embedding/tree/107b09b19ea3628acbd42615ee9ad59b82f604a3) and [3B](https://huggingface.co/kakaocorp/kanana-2-3b-embedding/tree/2c85dbe61af8ff033d2c9d46a686c665153069aa) | 4,096 | 4,095 | The tokenizer prepends one beginning-of-text marker. Padding and automatic truncation are disabled for counting. |
| [`nlpai-lab/KURE-v3`](https://huggingface.co/nlpai-lab/KURE-v3/blob/5b0494e801cd5cc21234012df1b83cfdb42b2065/README.md) | 8,192 | 8,192 | The standalone tokenizer adds no automatic special tokens. Include the [query or passage prefix](https://huggingface.co/nlpai-lab/KURE-v3/blob/5b0494e801cd5cc21234012df1b83cfdb42b2065/config_sentence_transformers.json) for retrieval. |
| [`nlpai-lab/KURE-v2`](https://huggingface.co/nlpai-lab/KURE-v2/blob/ff13f397c01e74eb5eb849b41ebd52c275fcb7c5/README.md) | Unknown | Unknown | The card describes 8,192-token documents and 64-token query expansion. The [sentence encoder](https://huggingface.co/nlpai-lab/KURE-v2/blob/ff13f397c01e74eb5eb849b41ebd52c275fcb7c5/sentence_bert_config.json) declares 8,191 and the [tokenizer](https://huggingface.co/nlpai-lab/KURE-v2/blob/ff13f397c01e74eb5eb849b41ebd52c275fcb7c5/tokenizer_config.json) declares 255. Supply a deployment-specific limit. |
| [`nlpai-lab/KURE-v1`](https://huggingface.co/nlpai-lab/KURE-v1/blob/713cb98d202144a8b153da9fe023a4304a7fd097/sentence_bert_config.json) | 8,192 | 8,190 | Reserve two positions for `<s>` and `</s>`. |
| [`dragonkue/BGE-m3-ko`](https://huggingface.co/dragonkue/BGE-m3-ko/blob/7074d66aa46562342193ca4feb3d89bf9dad71b4/README.md) | 8,192 | 8,190 | The card and [sentence encoder](https://huggingface.co/dragonkue/BGE-m3-ko/blob/7074d66aa46562342193ca4feb3d89bf9dad71b4/sentence_bert_config.json) allow 8,192, including two special tokens. The standalone [tokenizer](https://huggingface.co/dragonkue/BGE-m3-ko/blob/7074d66aa46562342193ca4feb3d89bf9dad71b4/tokenizer_config.json) defaults to 1,024. Check which truncation settings the application uses. |

The [inventory](../models.md#embeddings) includes the remaining profiles. The three jhgan profiles allow 126 raw tokens in a 128-position window. KoE5 and multilingual-e5-small-ko-v2 allow 510 in 512. Both KURE Sparse sizes and snowflake-arctic-embed-l-v2.0-ko allow 8,190 in 8,192.

With truncation disabled, each repetition of ` 서울` encodes to one raw token on the 15 embedding profiles. At the raw limit and one token above it, the tests check both counts and context decisions. The KURE-v2 profile keeps the fit decision unknown.

For [reranking](../application.md#reranking), the KURE Base, KURE Nano and Korean BGE checkpoints use three different input formats. All three have 8,192 positions including formatting. Count the whole query–document pair for each candidate.

### Checkpoint prompts

For NGA-KR, concatenate the [query prefix](https://huggingface.co/NGA-KR/ko-embed-midm/blob/6372c063f30e4705d4863ffb8ca4b23cd0176388/config_sentence_transformers.json) and text before counting. On `서울역에서 부산행 KTX는 몇 번 승강장에서 타나요?` the individual counts are 17 and 15. Tokenizing the complete string gives 30. Documents have no prefix.

The [prompt fixtures](../evidence/korean-prompts.json) use the same 128 inputs with Transformers 5.23.0 and Tokenizers 0.23.2. For [A.X-4.0](https://huggingface.co/skt/A.X-4.0/blob/a3393fd67bf09a34a85e66dfd2c2da61c4497b67/tokenizer_config.json), [A.X-K1](https://huggingface.co/skt/A.X-K1/blob/de35cff14d27295fd58f81d6876547e540177ad3/chat_template.jinja) and [A.X-K2](https://huggingface.co/skt/A.X-K2/blob/52db6630c21d47cee9abdf126d121d4d3abefb33/chat_template.jinja), render one user string with `add_generation_prompt=True` and encode without adding special tokens. `user_message` and the equivalent canonical request replay all 384 lengths. K1 and K2 preserve whitespace and end with `</think>` by default. Tool prompts, thinking mode and conversation histories are outside this comparison.

The replay loads the pinned tokenizer and template without the full model configuration. For A.X-4.0, adding the [model configuration](https://huggingface.co/skt/A.X-4.0/blob/a3393fd67bf09a34a85e66dfd2c2da61c4497b67/config.json) makes Transformers 5.23 select a Qwen2 tokenizer in place of GPT2. This changes 80 of the 128 raw counts and 80 of the 128 prompt counts. For example, `개발자@example.co.kr에서 ₩10,000을 썼어요.` has 16 raw and 21 prompt tokens with the pin, and 19 and 24 with the configured loader. K1 and K2 match either way on this set. [Export the configured backend](#match-the-tokenizer-your-application-uses) when that is what your application runs.

For KURE-v3 the caller chooses the retrieval task. Pass the literal prefix and text together, e.g. `counter.text("query: 한글 형태소 분석")` or `counter.text("passage: 한글 형태소 분석")`. Counting the two prefix choices on every study input gives 256 further checks. Tocolo leaves the prefix out unless supplied by the caller.

To verify these counts independently, use the [checkpoint replay environment](model-gaps.md#openembed-processor) and the full tokenizer cache. For each relative path in `source_sha256` in the prompt fixtures, place the file at `<sources>/<org>/<model>/<filename>` using the revision in the [pins](../../data/artifacts.json). For the three A.X comparisons alone run `python3 scripts/eval/verify_checkpoint_inputs.py --cache ./tokenizers --korean-chat-sources <sources>`. To include KURE, use `--korean-sources` in place of `--korean-chat-sources`. The script verifies the files before loading templates locally.

### Catalog regression tests

With the pinned tokenizers in a digest-named cache, run the [catalog suite](../../tests/korean.rs) against both builds. These tests reuse the archived reference count hashes, so the remaining study snapshot and the Python reference engine are optional for this step.

```sh
TOCOLO_TEST_CACHE=./tokenizers cargo test --locked --release --features parallel --test korean -- --include-ignored
TOCOLO_TEST_CACHE=./tokenizers cargo test --locked --release --features parallel,hf-tokenizers --test korean -- --include-ignored
```

[Artifact licenses and hashes](../../data/artifacts.json) reflect the upstream snapshots. Review checkpoint terms before redistributing assets. See [coverage gaps](model-gaps.md) for follow-up work.
