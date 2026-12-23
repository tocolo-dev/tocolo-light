# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

Fast offline token estimation for UTF-8 text, chat message lists, and multimodal
metadata. The Rust core has **zero runtime dependencies**, runs with
`#![no_std]` and `#![forbid(unsafe_code)]`, allocates nothing per count, and
requires no tokenizer files, model weights, network access, or credentials.

Use Light for fast offline estimates. Use full Tocolo with a supported exact
tokenizer and the correct framing for a hard limit. For billing, rely on the
provider’s usage report.

## How the defaults compare

| Method | Everyday WAPE | Long-form WAPE | Everyday / long-form warm Rust time |
| --- | ---: | ---: | ---: |
| Unicode scalar count divided by four, rounded up | 34.20% | 63.42% | Varies by string representation |
| `tokens(text)`, no model selected | 8.89% | 16.76% | 191 ns / 3.62 µs |
| `Estimator::new("gpt")` or another matching family | 2.58% | 1.92% | 270 ns / 3.64 µs |
| Full Tocolo with the matching exact tokenizer | Reference | Reference | 5.01 µs / 695 µs |

Errors pool the 19 exact and seven proxy families on the frozen `policy19`
labels. Timings use one family, `o200k`, on an Apple M5 Max. Full Tocolo is
the baseline for exact text. Proxies are local estimates of closed models.
See [accuracy](docs/accuracy.md) for the separate scores and [timings](docs/benchmarks.md)
for caveats. Exact decision thresholds always need a separate check.

## Why Tocolo Light

- **Model-specific estimates for 26 families**: Pass a
  supported model ID, 1-word shorthand (`"gpt"`, `"claude"`, `"gemini"`, `"llama"`,
  `"qwen"`, `"grok"`, `"deepseek"`, `"mistral"`, `"glm"`, `"kimi"`, `"cohere"`),
  or `Estimator::for_model` / `--loose` to match future snapshots with automatic
  `Universal` fallback.
- **Sub-200 KiB drop-in replacement for `chars / 4`**: Call `tokens(text)` with
  no model argument (or import `tocolo-light/universal` at **`314.4 KiB` raw /
  `194.0 KiB` gz9** WASM, **`4.05 ms`** cold Node boot) for a model-agnostic
  estimate built from median coefficients for ten families (**7.56%** Exact-19 / **8.89%** All-26 WAPE on held-out
  `policy19/everyday` vs **34.20%** for `chars / 4`, within 0.90 percentage points of the
  best possible single count for those 26 reference values per input).
- **L2-resident unified architecture (`TLV3` v5)**: 192 KiB active long-text
  working set (`Pair2 + Tagged Four64` with collision-free 32-bit Fibonacci
  hashing), compact short-text precision (`Words128K` + co-adapted `ShortTri32`
  for `<= 512 B`), single-buffer `GROUP=64` grouped reads, `16 KiB` mid-band +
  `mix24` (`24 KiB`) sampling above `128 KiB`, and inline SWAR uniform-run
  protection.
- **Compact distribution footprints**: **`3.5 MiB`** compressed `.crate`
  (with pre-paged `418 KiB` `src/runs.bin` and 4-way SWAR `Words128K`, well under
  crates.io's 10 MiB cap); **`7.1 MiB`** full all-26 + `Universal` WASM binary
  (cleanly under V8's 8 MiB main-thread sync-compile cap so **both Node and
  browsers run full estimation synchronously**); **`314.4 KiB` raw / `194.0 KiB`
  gz9** edge WASM via `tocolo-light/universal` / `--no-default-features --features universal-only`
  (`192 KiB` L2 working set across every length, 100% bit-exact with full
  `Profile::Universal`). Both npm entry points require a runtime that permits
  synchronous WebAssembly compilation. The `v1`-only build uses `--no-default-features`.
- **Asymmetric O(1) & RAG/Agent primitives across all 10 languages**:
  - `Stream` (40 B) + `ByteStream` + `core::fmt::Write` + O(1) **`Stream::resume`**
    (**1.7 ns** seed on a 53 KiB prefix and **555 ns** per 2 KiB update in Rust).
    Synchronized Python `abi3` updates measured **170 ns** for 11 bytes and
    **609 ns** for 2 KiB on the test host. See [benchmark details](docs/benchmarks.md).
  - `Fragment` (64 B) O(1) associative monoid: **25.0 ns** 3-way `join`,
    **26.8 ns** parity-invariant **`Fragment::averaged_tokens`**, **64.1 ns**
    53 KiB prompt `splice`.
  - Single-pass O(budget) boundary-aware `truncate_at` (`Char`, `Word`, `Line`,
    `Paragraph`, **`~0.62 µs`** for 56 KiB -> 512 tokens in Rust, **`1.5 µs`** in
    Node) and overlapping RAG `chunks_with` via exact single-pass
    `overlap_start` (**`26.3 µs`** on 56 KiB in Rust; on 256 KiB docs,
    **`133.5 µs`** in Go, **`137.6 µs`** in Swift, **`148.4 µs`** in Python
    `abi3`, **`247.4 µs`** in Node WASM — the Rust iterator borrows slices and language bindings may copy
    or encode the text), plus `fits` O(1) fast path and L2-friendly single-pass
    11-profile `tokens_range` + profile-major micro-batched `tokens_range_batch`
    (**`379.8 ns/item`** in Rust = `~35 ns/model`, **`365–987 ns/item`** across
    Swift, Go, Node, Chrome, Python, JVM, and Ruby; **`1.23×`** on mixed Node
    batches).
- **Chat, tool schemas, sliding-window eviction & 5–10 ns multimodal metadata**:
  Zero-alloc `chat_tokens`, `tools_tokens`, `request_tokens`, and single-pass
  O(N) `fit_messages` (evicting oldest non-leading turns to fit a budget), plus
  `media::Profile` / `MediaEstimator` for still images, audio, and video across
  17 profiles (100+ verified model IDs: GPT-4o/4.1/5–6, o1/o3, Claude, Gemini
  2.5–4, Gemma 4, Llama 4, and Qwen).

Before applying a fit plan, check that the required instructions and
latest question survived. Reserve room for output, tools and attachments.
The [integration guide](docs/integrations.md) includes a tested example,
streaming and chunking caveats, and CLI exit codes.

## Quickstart

### Rust

```rust
use tocolo_light::{Estimator, Message, Mode, media, tokens, tokens_range};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let counter = Estimator::new("claude")?;
    let result = counter.estimate("hello world");
    assert_eq!(result.method, "tocolo-light-v3");
    let prefix = counter.truncate("The quick brown fox jumps over the lazy dog.", 4);
    println!("Fitting prefix {prefix:?}");

    let quick = tokens("hello world");
    let spread = tokens_range("hello world");
    assert_eq!(quick, spread.median);

    let mut stream = counter.stream();
    let first = stream.push("hello ").ok_or("stream overflow")?;
    stream.push("world").ok_or("stream overflow")?;
    assert_eq!(stream.tokens(), counter.with_mode(Mode::Full).tokens("hello world"));
    let mut resumed = counter.resume("hello ", first).ok_or("invalid seed")?;
    resumed.push("world").ok_or("stream overflow")?;

    let frag = counter.prepare("hello ").join(counter.prepare("world"))?;
    assert_eq!(frag.tokens(), stream.tokens());
    println!("Averaged estimate {}", frag.averaged_tokens());

    let chat = counter.chat_tokens([
        Message::new("system", "Be concise."),
        Message::new("user", "Explain BPE in one sentence."),
    ]);
    println!("Estimated chat tokens {chat}");

    let img = media::Profile::new("gpt-6-astra")?.count(media::Part::Image {
        width: 2048, height: 2048, detail: media::Detail::High,
    })?;
    assert_eq!(img.image, 3000);
    Ok(())
}
```

### CLI

```sh
# Zero-config universal estimate (defaults to universal + selective):
tocolo-light 'hello world'

# Codebase profiler, dataset JSONL, and boundary-aware overlapping RAG chunker:
tocolo-light --dir src --top 10 -m claude
tocolo-light --jsonl --file prompts.jsonl -m gpt-4o
tocolo-light --chunks 256 --overlap 32 --split word --file README.md

# Model-aware JSON output, budget check (--fits), compare, chat+tools, and media:
tocolo-light --model claude --json 'hello world'
tocolo-light --compare --file prompt.md
tocolo-light --chat -m claude --json --file request.json
tocolo-light -m gpt-6-astra --media image:2048x2048:high --json
tocolo-light --model gpt-4o --fits 4096 --file prompt.txt
tocolo-light --model gpt-4o --truncate 512 --file doc.txt
tocolo-light --families

# Legacy v1 engine (defaults to o200k + balanced):
tocolo-light --v1 --model gpt-4o --json 'hello world'
```

### Python, JavaScript / TypeScript, and 7 More Languages

```python
import tocolo_light as tl

est = tl.Estimator("claude")                                # ~1.3–2.6% WAPE (1-word shorthand)
est.tokens("hello world")
est.chat_tokens([{"role": "user", "content": "Hello!"}])    # chat framing
st = est.stream()                                           # One stream per ordered response
tl.tokens("hello world")                                    # model-agnostic chars/4 drop-in (~8.9%)
tl.tokens_range("hello world 中文🚀")                       # (low, median, high) across Universal and 10 families
tl.MediaEstimator("gpt-6-astra").image(2048, 2048, "high")  # 3000 image tokens (metadata-only)
```

```js
import { Estimator, MediaEstimator, tokens, tokensRange } from "tocolo-light";
// For smaller Node or browser bundles use the Universal subpath instead.
// import { tokens } from "tocolo-light/universal";

const est = new Estimator("claude");                        // ~1.3–2.6% WAPE, sync in Node & browsers!
est.truncate("A passage to index. ".repeat(200), 512);
est.chatTokens([{ role: "user", content: "Hello!" }]);
tokens("hello world");                                      // model-agnostic chars/4 drop-in (~8.9%)
tokensRange("hello world 中文🚀");                          // { low, median, high } across Universal and 10 families
new MediaEstimator("google/gemini-3-flash-preview").video(320, 176, 10_000, "auto", true);
```

See [docs/bindings.md](docs/bindings.md) for C, C++, Python, JS/TS/WASM, Go,
Swift, Ruby, Java, Kotlin, and C#/.NET examples and local build instructions.

## Release measurements

`Selective` on the 19 exact local tokenizers produced **2.59%** weighted
absolute percentage error (WAPE) on 13,169 everyday texts, **1.90%** on
309 Chinese long documents and **1.33%** across 2,602 agent histories
rendered two ways. Aggregate WAPE does not bound the error on one request.
For example, 862 of the 98,876 agent estimates missed by more than 5%.
The model-free path uses a separate central estimate and has a wider spread.

In one release audit, model-aware Rust counting was 17–191× faster than
regular Tocolo on the everyday and long-form panels, depending on the panel
and cache state. Twelve comparisons on large code, search and multilingual
histories yielded 21–193× on the first traversal. A first traversal is the
average per item in a fresh process after setup. The checks cover local
text counts. Serialization, bindings and server round trips cost extra.

Use a wider review band when a miss is costly. A fixed 5% buffer left zero
overflows at seven test caps and missed some requests at other capacities.
See [the accuracy report](docs/accuracy.md) before using a threshold.

### Modes

| Mode | Scored Payload | Best For |
| --- | --- | --- |
| **`Selective`** (default) | Short words/tris `<= 512 B`, full scan `<= 4 KiB`, `4 / 16 / 24 KiB` | Default general, chat, and agent workloads |
| `Balanced` | Short words/tris `<= 512 B`, exact `<= 8 KiB`, `8 / 24 / 32 KiB` | Extra stability on heterogeneous mega-documents |
| `Fast` | `Pair2 + Four64`, up to `2 KiB` | Ultra-fast high-volume screening (`166 ns` warm) |
| `Tiny` | `Pair2 + Four64`, up to `512 B` | Minimal-cost rough previews |
| `Full` | Every byte (`Pair2 + Four64`) | Matches `Stream` and `Fragment` bit-for-bit |

## Documentation & Interactive Playground

- **Offline Browser Playground**: Run `python3 scripts/package.py --only js` and
  open `dist/tocolo-light.html` (5-tab offline WASM playground: Estimate &
  Truncate, Compare Models, **Chunking Lab** with live overlap shading, Chat
  Messages, and Media Calculator). Static landing page in
  [site/index.html](site/index.html).
- **Guides**:
  - [docs/v3.md](docs/v3.md) — Unified engine architecture, tables, and Cargo features
  - [docs/models.md](docs/models.md) — All 26 calibrated profiles, shorthands, and routing
  - [docs/bindings.md](docs/bindings.md) — All 10 language bindings and build instructions
  - [docs/integrations.md](docs/integrations.md) — Drop-in recipes for OpenAI, Anthropic, Vercel AI SDK, RAG, & CLI
  - [docs/media.md](docs/media.md) — Chat message framing and metadata-only multimodal accounting
  - [docs/benchmarks.md](docs/benchmarks.md) — Hardware timings, startup cost, and peer comparisons
  - [docs/releasing.md](docs/releasing.md) — Packaging, verification matrix, and release workflow
  - [docs/research/README.md](docs/research/README.md) — Archived calibration lab studies and raw JSON logs
  - [llms.txt](llms.txt) · [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)
- **Legacy v1**: Still available under `tocolo_light::v1`, CLI `--v1`, C ABI
  `tocolo_light_v1_*`, and `V1Estimator` in every binding (and as a `~348 KiB`
  WASM build with `--no-default-features`).

```sh
cargo test --workspace --locked --offline
cargo test --no-default-features --locked --offline
cargo run --release --locked --offline --example speed
```

[MIT License](LICENSE) · [Attribution](NOTICE)
