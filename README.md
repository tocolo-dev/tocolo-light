# Lexcount

Lexcount is a Rust library for counting tokens inside an application. Python, Node.js, TypeScript, C and WebAssembly consumers use the same counting code. Counting runs offline. Model weights and API credentials are unnecessary.

The catalog covers **424 model identifiers**, including GPT, Claude, Gemini, Qwen, MiniMax, Kimi, Amazon Ergo, DeepSeek, embedding models and speech models. It includes 92 audio, 71 image and 24 PDF profiles. Each result identifies its method and whether it is exact, a documented formula, or an estimate. The catalog distinguishes checkpoint identifiers from hosted aliases. [All model IDs](docs/models.md) · [Accuracy and evidence by family](docs/coverage.md)

## Rust

From a checkout, add `lexcount = { path = "../lexcount" }` to the consuming application's dependencies. The default build includes portable SentencePiece and media readers. The CLI and C ABI are opt-in Cargo features.

```rust
use lexcount::{Counter, Options};

fn main() -> Result<(), lexcount::Error> {
    let counter = Counter::new("gpt-4o", Options::default())?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    let tokens = counter.text_batch(&["hello world", ""])?;
    assert_eq!(tokens, [2, 0]);
    assert_eq!(counter.check_context(tokens[0], 256)?.fits, Some(true));
    Ok(())
}
```

A `Counter` can be shared across threads. Use a `CounterPool` to open several models with shared verified artifacts. For in-memory storage, pass pinned bytes to `Counter::from_artifact_bytes`. Setting `exact_text: true` rejects raw-text estimates, including a missing external vocabulary.

## Python and TypeScript

Build the wheel and npm archive for the current platform with Rust, Python 3.11+, Node 20+ and npm. Install them from the checkout. The wheel supports Python 3.10 and later.

```sh
python3 scripts/package_native.py
python3 -m pip install dist/lexcount_native-2.0.0-*.whl
npm install ./dist/lexcount-native-2.0.0-*.tgz
```

```python
from lexcount import Counter

with Counter("gpt-4o") as model:
    prompts = ["hello world", "こんにちは"]
    print(model.text_batch(prompts))
    print(model.chat({"messages": [{"role": "user", "content": prompts[0]}]}))
    print(model.cost({"input": 1_000, "output": 100})["total_usd"])
```

```ts
import { Counter } from "lexcount-native";

const counter = new Counter("gpt-4o");
try {
  const counts = counter.textBatch(["hello world", "こんにちは"]);
  console.log(counter.planBatch(counts, { max_tokens: 256, max_items: 8 }));
} finally {
  counter.close();
}
```

The packages expose catalog lookup, multi-turn counts on supported profiles, context checks, cost estimates, text shaping, and both paths and byte buffers for media. Node calls are synchronous. A worker thread can handle large documents without blocking an event loop. [Application guide](docs/application.md) · [TypeScript definitions](bindings/node/index.d.ts) · [Python types](bindings/python/lexcount/__init__.pyi) · [C header](bindings/include/lexcount.h)

## Provision a tokenizer

Bundled counters work immediately. For an external tokenizer, install the CLI from the checkout and provision only the selected artifact. The install command verifies the digest and byte length before replacing the cache entry. A local import accepts `--file /path/to/tokenizer`. The cache can be copied to a disconnected deployment.

```sh
cargo install --path . --locked --features cli
lexcount --cache ./tokenizers cache install Qwen/Qwen3-8B
lexcount --cache ./tokenizers --exact-text text Qwen/Qwen3-8B '你好，世界'
lexcount --cache ./tokenizers cache status Qwen/Qwen3-8B
```

Pass the cache directory when opening counters. Without an installed artifact, raw counting uses a labeled fallback unless exact text is required. Corrupt files return an error. The installer reports the revision, license and source URL. [Artifact manifest](data/artifacts.json)

## Coverage and verification

| Input or operation | What Lexcount counts |
| --- | --- |
| Raw text | Ordinary input for the selected tokenizer or model-specific estimate |
| Chat and tools | Selected GPT-4o Chat Completions, Amazon Ergo conversations, Claude Messages and Google SDK text requests. Many more models have a measured single-user profile. [Request profiles](docs/application.md#structured-requests) |
| Image, PDF, audio | Model-specific contributions from image dimensions, PDF processing, PCM frames or WAV headers. [Units and limitations](docs/architecture.md) |
| Context and cost | Published limits for 238 IDs and flat snapshot prices for 192. Callers can supply private limits and rate sheets. [Budgeting and pricing](docs/application.md#budgeting-and-pricing) |

The release suite runs offline once Cargo dependencies and the tokenizer cache are present. The repository includes standalone evaluation scripts and archived public measurements. The distribution build excludes the research datasets. [Verification results](docs/verification.md) · [WebAssembly build](docs/application.md#webassembly) · [Release changes](CHANGELOG.md)

```sh
cargo test --release --locked --features cli,ffi
LEXCOUNT_TEST_CACHE=/path/to/full/cache cargo test --release --locked --features cli,ffi -- --include-ignored
```

Original code is MIT licensed. Third-party code and external tokenizer artifacts retain their own licenses. [License](LICENSE) · [Notices](NOTICE)
