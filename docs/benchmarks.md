# Choosing a token counter

| If you need to… | Start with |
| --- | --- |
| Use OpenAI token IDs, inspect an encoding or decode a sequence | [tiktoken](https://github.com/openai/tiktoken) |
| Train a tokenizer or produce model inputs, attention masks and offsets | [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/api/tokenizer) |
| Check a context budget, split documents, compare model costs or count a request locally | [Tocolo](application.md) |
| Verify what a specific hosted deployment counted | [Provider count endpoints or recorded usage](live-verification.md) |

If your application already produces token IDs for inference, use their length. A separate tokenizer adds work and can disagree about special tokens. Tocolo is most useful **before** inference, when you have text, a model name and a budget.

## Python batch latency

How long does it take to get one integer per input from Python? This run counted [31 inputs](../tests/fixtures/common_prompts.json) with each of six local tokenizers. The batch contains 179,773 UTF-8 bytes of prose, code, multilingual text and structured data. All methods agreed on **186 individual counts** before timing.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/python-count-dark.svg">
  <img alt="Median time in milliseconds to count a batch on one worker. Each row compares Tocolo with the faster of two calls to the reference library. Values follow below." src="assets/python-count-light.svg" width="860">
</picture>

<!-- python-count:start -->
Apple M5 Max · CPython 3.13.17 · Tocolo 2.1.0 · tiktoken 0.14.0 · Tokenizers 0.23.3 · 30 rounds

| Model | Tocolo (ms) | Reference call | Reference (ms) |
| --- | ---: | --- | ---: |
| `gpt-4o` | 1.13 | `encode_to_numpy` | 4.60 |
| `text-embedding-3-small` | 1.03 | `encode_to_numpy` | 6.65 |
| `Qwen/Qwen3-8B` | 1.23 | `encode_batch_fast` | 23.14 |
| `google/gemma-4-12B-it` | 4.51 | `encode_batch_fast` | 21.74 |
| `BAAI/bge-m3` | 3.13 | `encode_batch_fast` | 14.03 |
| `BAAI/bge-large-en-v1.5` | 0.86 | `encode_batch_fast` | 22.05 |
<!-- python-count:end -->

[Raw rounds and counts](evidence/python-count-latency.json) · [Benchmark script](../scripts/verification/compare_clients.py)

### What the timings include

- Each measurement starts with the same in-memory Python strings and ends with a list of lengths. Tocolo calls `Counter.text_batch` with `exact_text=True` on the accelerated wheel. No sampling, request framing, special-token recognition or cached document revisions are involved.
- For the two OpenAI encodings, the script takes the length of each `encode_ordinary` result and separately measures `encode_to_numpy` with special-token rejection disabled. For the other four profiles it loads the identical SHA-256-verified `tokenizer.json`, disables padding and truncation, and measures both `encode_batch_fast` and individual `encode` calls without added special tokens.
- Token IDs and encoding objects cost time to construct. The comparison measures what a **count-only Python caller** pays through these APIs. It cannot establish the relative speeds of the underlying algorithms or predict how long model inference takes.
- The chart uses the lower reference median on each row. Method order rotates through all six permutations. Each round averages one or more calls. The report records the call counts, medians, individual samples, input counts, package versions and binary fingerprints.
- Everything is warm. Imports, tokenizer construction, cache installation and disk reads are outside the timed loop. Reusing strings and tokenizer caches can affect all three libraries. One worker on a single machine cannot predict performance on another CPU, a tiny prompt, a cold process or a service under load.

### Reproduce the comparison

On macOS or Linux, follow the [verification prerequisites](../verification/README.md) and run these commands from a checkout. The first steps install reference files and packages. The comparison itself uses local files.

```sh
python3 scripts/verification/run.py prepare
python3 scripts/package_native.py --only wheel
uv venv --python 3.13 target/bench-python
uv pip install --python target/bench-python/bin/python \
  dist/tocolo_native-*-abi3-*.whl tiktoken==0.14.0 tokenizers==0.23.3 numpy==2.5.5
target/bench-python/bin/python scripts/verification/compare_clients.py \
  --rounds 30 --out target/python-count-latency.json
```

Use a clean `dist/` or select one wheel explicitly. Keep your output under `target/` to preserve the archived figures. The comparison uses its own environment so the pinned offline verification oracle can stay independent.

## Other workloads

For Rust startup, streaming, large documents, sampling, chunking and trimming, run the [workload suite](../examples/bench_suite.rs) with a populated cache.

```sh
TOCOLO_TEST_CACHE=target/verification/assets TOCOLO_BENCH_EXTENDED=1 \
  cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
```

For release decisions use the [paired revision benchmark](../verification/README.md) on the same host with identical feature flags and assets. Measure cold open separately from calls on a reused counter. Large repeated inputs can benefit disproportionately from local word caches. Sampled file throughput divides logical file size by elapsed time, while only a fraction of the bytes are read. Compare error and bytes sampled alongside latency.
