# Tocolo

**English** · [中文](docs/i18n/README.zh-CN.md) · [日本語](docs/i18n/README.ja.md) · [Español](docs/i18n/README.es.md) · [Français](docs/i18n/README.fr.md) · [한국어](docs/i18n/README.ko.md)

Tocolo (pronounced *toko-lo*, short for *Token Counting Locally*) counts and estimates tokens on your machine. Check whether an LLM request fits, split documents for embeddings or estimate cost before you send anything. The Rust library, CLI and language bindings share one engine. Counting needs no network, API key or model weights.

The [catalog](docs/models.md) covers **772 model identifiers**, including aliases. For raw text, 42 use a bundled exact encoding, 476 more have an exact tokenizer you can install, and 254 use estimates. [How coverage is measured](docs/coverage.md)

## Try it from the repository root · prints `2`

```sh
cargo run --release --locked --features cli -- -q text gpt-4o "hello world"
```

## Rust

With Tocolo checked out as `../tocolo` next to your project, add this dependency. Reuse the counter across calls. Spans are byte ranges and can split a UTF-8 character.

```toml
[dependencies]
tocolo = { path = "../tocolo" }
```

```rust
use tocolo::{Counter, Options};

fn main() -> Result<(), tocolo::Error> {
    let options = Options { exact_text: true, ..Default::default() };
    let counter = Counter::new("gpt-4o", options)?;
    assert_eq!(counter.text("hello world")?.tokens, 2);
    assert_eq!(counter.token_spans("hello world")?, vec![0..5, 5..11]);
    Ok(())
}
```

## Python

[Build and install the wheel](docs/examples.md#python--nodejs--typescript), then compare raw text with a structured prompt.

```python
from tocolo import Counter

with Counter("gpt-4o") as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    profile = counter.profile_request({
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
    })
    print(profile["total"], profile["sections"])
```

**In an application, open each model once.** Pass the cache directory for [installed tokenizers](docs/application.md#install-a-tokenizer). Reuse the counter across requests and close it at shutdown. A [counter pool](docs/application.md#counter-lifetime) shares tokenizer data across models.

Editing a long prompt? Pass each complete revision to [`counter.recount(text)`](docs/application.md#edited-documents). It reuses unchanged regions when the tokenizer can split them safely. Recount can retain text, so keep a separate counter per document or tenant. [Binding versions and methods](docs/bindings.md)

Coming from Lexcount? See the [migration guide](docs/migration.md).

## How to read a count

- `exact` — The count matches the selected local tokenizer.
- `formula` — A model-specific rule gives the count. The `unit` field tells you what was counted, such as tokens, encoder positions or codec frames.
- `estimate` — The count uses a reconstruction, proxy, sampling or fallback.

Check `quality` and `method` on the result of `text()`. The faster `text_batch()` returns integers only. To reject raw-text estimates, set `exact_text: true` in Rust or `exact_text=True` in Python. Chat framing, tools and media can still change the provider’s total. For an unlisted model, [load your own tokenizer](docs/application.md#bring-your-own-tokenizer).

## Go further

- [Examples for Rust, Python, Node.js/TypeScript, C, C++, Swift, Ruby, Go, Java/Kotlin, C#/.NET, WebAssembly and the CLI](docs/examples.md)
- [Requests, batching, chunking and pricing](docs/application.md) · [Reranking](docs/application.md#reranking)
- [Embedding limits, images, PDFs, audio and video](docs/multimodal.md)
- [Korean tokenizer study](docs/studies/korean-tokenizers.md) · [한국어 사용 가이드](docs/i18n/korean.md)
- [Python benchmarks against tiktoken and Hugging Face](docs/benchmarks.md)
- [Verification](docs/verification.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)
