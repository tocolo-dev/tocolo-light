# Editing text with the Qwen2.5-Max tokenizer

This study uses the legacy DashScope `qwen-max` route to test how edits near a window boundary affect a count. [Alibaba](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/qwen-max) links this ID to the January 25, 2025 snapshot of [Qwen2.5-Max](https://qwenlm.github.io/blog/qwen2.5-max/). The [main performance suite](performance-ci.md) uses Qwen4 and Qwen3.8. The [SDK model list](https://github.com/dashscope/dashscope-sdk-python/blob/6ecd574b90d3e02a2de3710032616d956fe14733/dashscope/legacy_1x/tokenizers/tokenizer.py) identifies the Qwen-7B-Chat vocabulary. This documents the local reference. It cannot establish the hosted checkpoint or billing behavior.

| ID | Local route with pinned files | Raw quality |
|---|---|---|
| `qwen-max` | DashScope SDK rules and Qwen-7B-Chat ranks | Estimate |
| `qwen4-max` | Inferred from Qwen4-35B-A3B | Estimate |
| `Qwen/Qwen4-35B-A3B` | Checkpoint ranked BPE | Exact |
| `Qwen/Qwen3.8-27B` | Checkpoint ByteLevel BPE | Exact |
| `Qwen/Qwen3-Embedding-0.6B` | Embedding checkpoint ByteLevel BPE | Exact |

### Why a one-character edit can change distant tokens

The [DashScope encoder](https://github.com/dashscope/dashscope-sdk-python/blob/6ecd574b90d3e02a2de3710032616d956fe14733/dashscope/legacy_1x/tokenizers/qwen_tokenizer.py) normalizes to NFC and packs newline-led pieces into windows of up to 100,000 Unicode scalars. It can split a long line inside a special marker. Each window is tokenized independently. For example, prepending `aaaa` to `"a " * 49998 + "<|im_start|>" + " word" * 1000` moves the split from inside the marker to immediately before it. The SDK count drops from 51,003 to 51,001.

[Recount](../application.md#edited-documents) computes this layout on the entire revision. It retains normalized text for this route under the existing 4 MiB cap. It reuses a part only when its bytes match, both edges remain valid and no new mandatory cut falls inside it. Streaming has a different contract because the eventual packing is unknown while bytes are still arriving.

### Verification

Provision the files separately. The [vocabulary license](https://huggingface.co/Qwen/Qwen-7B-Chat/tree/93a65d34827a3cc269b727e67004743b723e2f83) applies. Run from the repository root with Python and the [verification dependencies](../../verification/requirements.txt), including tiktoken 0.14.0.

```sh
set -eu
sdk=target/dashscope-reference
mkdir -p "$sdk"
base=https://raw.githubusercontent.com/dashscope/dashscope-sdk-python/6ecd574b90d3e02a2de3710032616d956fe14733/dashscope/legacy_1x/tokenizers
for name in qwen_tokenizer.py tokenizer_base.py; do
  curl --fail --silent --show-error "$base/$name" -o "$sdk/$name"
done
python3 scripts/fetch_tokenizer.py qwen-max --cache target/verification/assets
cargo build --release --locked --lib --features ffi,parallel
```

The [optional comparison](../../scripts/verification/check_dashscope.py) runs offline and checks SHA-256 digests of both source files and the vocabulary. It imports only the two pinned SDK modules from an isolated copy. Choose the trusted library built above.

```sh
lib=target/release/libtocolo.so
if [ "$(uname -s)" = Darwin ]; then lib=target/release/libtocolo.dylib; fi
for workers in 1 2 4; do
  for seed in 141323741 141323742 141323743; do
    RAYON_NUM_THREADS=$workers python3 -I scripts/verification/check_dashscope.py \
      --sdk "$sdk" --library "$lib" --seed "$seed"
  done
done
```

On December 12, 2026 all nine runs passed. Each included 398 revisions, covering normalization, special tokens, line breaks and edits near packing boundaries. The 3,582 comparisons include repeated inputs across worker counts. Each revision must agree with the SDK and preserve the entire fresh local count, including its quality.

### Local timings

On macOS ARM64 with two Rayon workers, [the editing benchmark](performance-ci.md#editing-performance) used 11 measured rounds. On the 75,732-byte `src/lib.rs` sample, an edit in the middle took 37 µs versus 242 µs to recount from scratch. Initial indexing took 326 µs versus 268 µs for a single full count. Reuse benefited successive edits.

| Input | Middle edit speedup | End edit speedup |
|---|---:|---:|
| Source file | 6.54× | 7.35× |
| Source file repeated four times | 4.05× | 4.01× |
| Marker crossing the first window, as above | 1.09× | 9.07× |
| Repeated decomposed accents and special markers | 1.17× | 1.18× |

These measurements include the Python binding and full document transfer. Window movement can invalidate cached work far from the edit. Normalization still examines the full input. Use ordinary counting for one-off inputs.
