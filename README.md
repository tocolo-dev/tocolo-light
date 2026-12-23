# Tocolo Light

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

Fast offline token estimation for UTF-8 text, chat message lists, and multimodal
metadata. The Rust core has **zero runtime dependencies**, runs with
`#![no_std]` and `#![forbid(unsafe_code)]`, allocates nothing per count, and
requires no tokenizer files, model weights, network access, or credentials.

Use full Tocolo with a supported exact tokenizer for hard context limits or
billing. Tocolo Light sits in the sweet spot between full BPE tokenizers and
`chars / 4` — **19×–337× faster** than exact tokenization with **1.3%–2.6%
WAPE** when you pass a model family (and **7.56%** Exact-19 / **8.89%** All-26
when no model is known via `Universal`, vs **34.2%** for `chars / 4`).

## At a Glance: How Tocolo Light Compares

| Approach | Everyday Error | Longform Error | Agent Overflows (5% margin) | Speed (Everyday / Longform) | Footprint | Best For |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `chars / 4` | `34.2%` | `63.4%` | High | `~5 ns` / `~2 µs` | `0 B` | Rough ASCII-only guesses (breaks on CJK/code/JSON) |
| **`tocolo-light/universal`** *(no model arg)* | **`8.89%`** *(Ex19: `7.56%`)* | **`16.76%`** *(floor: `16.2%`)* | Model spread | **`221 ns`** / **`0.86–4.2 µs`** | **`191 KiB` gz9** WASM | Model-agnostic drop-in for `chars / 4` & edge runtimes |
| **`tocolo-light`** *(pass `"gpt"`, `"claude"`, …)* | **`2.59%`** *(26/26 ≤5%)* | **`1.90%`** *(19/19 ≤3.1%)* | **`0 / 49,438`** | **`258 ns`** / **`2.36 µs`** | **`3.5 MiB`** crate · **`7.1 MiB`** WASM | Production prompt budgets, RAG chunking, agent histories |
| Exact BPE (`tocolo` / `tiktoken`) | `0%` *(open vocabs)* | `0%` *(open vocabs)* | `0` *(when available)* | `5.5 µs` / `770 µs` *(19×–337× slower)* | `~4–10 MiB` / vocab | Hard billing limits & exact token IDs |

> **Why two accuracy tiers?** Real tokenizers (e.g. `claude` vs `gemini` vs `o200k`) genuinely disagree by 15%–40% on CJK, code, and JSON, so *any* single model-agnostic number hits an `~8%–16%` mathematical floor. Pass a 1-word family (`"gpt"`, `"claude"`, `"gemini"`, `"qwen"`, `"llama"`, …) whenever you know the target model for **~1.3%–2.6%** accuracy, or call `tokens_range(text)` to see the exact `(low, median, high)` spread across 10 frontier families.

## Why Tocolo Light

- **Model-aware precision across all 26 families (`1.3%–2.6%` WAPE)**: Pass any
  full model ID, 1-word shorthand (`"gpt"`, `"claude"`, `"gemini"`, `"llama"`,
  `"qwen"`, `"grok"`, `"deepseek"`, `"mistral"`, `"glm"`, `"kimi"`, `"cohere"`),
  or `Estimator::for_model` / `--loose` to match future snapshots with automatic
  `Universal` fallback.
- **Sub-200 KiB drop-in replacement for `chars / 4`**: Call `tokens(text)` with
  zero arguments (or import `tocolo-light/universal` at **`311.1 KiB` raw /
  `192.3 KiB` gz9** WASM, **`4.05 ms`** cold Node boot) for a model-agnostic
  10-frontier median (**7.56%** Exact-19 / **8.89%** All-26 WAPE on held-out
  `policy19/everyday` vs **34.20%** for `chars / 4`, within ~0.89% of the
  theoretical cross-model Oracle floor, on a single **`192 KiB`** L2 core).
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
  browsers run full estimation synchronously**); **`311.1 KiB` raw / `192.3 KiB`
  gz9** edge WASM via `tocolo-light/universal` / `--features universal-only`
  (`192 KiB` L2 working set across every length, 100% bit-exact with full
  `Profile::Universal` — fits Cloudflare Workers Free Tier's 1 MiB cap with >80%
  headroom); **`~348 KiB`** `v1`-only slim WASM via `--no-default-features`.
- **Asymmetric O(1) & RAG/Agent primitives across all 10 languages**:
  - `Stream` (40 B) + `ByteStream` + `core::fmt::Write` + O(1) **`Stream::resume`**
    (**1.7 ns** seed on a 53 KiB prefix; **555 ns** per 2 KiB update; **70.5 ns/push**
    in Python `abi3`, **12.4×** faster than `ctypes`).
  - `Fragment` (64 B) O(1) associative monoid: **25.0 ns** 3-way `join`,
    **26.8 ns** parity-invariant **`Fragment::averaged_tokens`**, **64.1 ns**
    53 KiB prompt `splice`.
  - Single-pass O(budget) boundary-aware `truncate_at` (`Char`, `Word`, `Line`,
    `Paragraph`, **`~0.62 µs`** for 56 KiB -> 512 tokens in Rust, **`1.5 µs`** in
    Node) and overlapping RAG `chunks_with` via exact single-pass
    `overlap_start` (**`26.3 µs`** on 56 KiB in Rust; on 256 KiB docs,
    **`133.5 µs`** in Go, **`137.6 µs`** in Swift, **`148.4 µs`** in Python
    `abi3`, **`247.4 µs`** in Node WASM — true `O(N)` zero-copy across all 10
    languages), plus `fits` O(1) fast path and L2-friendly single-pass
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

## Quickstart

### Rust

```rust
use tocolo_light::{Estimator, Message, Mode, media, tokens, tokens_range};

// 1. Model-aware estimation (~1.3%–2.6% WAPE; accepts full IDs or 1-word shorthands):
let counter = Estimator::new("claude")?;
let result = counter.estimate("hello world");
assert_eq!(result.method, "tocolo-light-v3");
let prefix = counter.truncate("The quick brown fox jumps over the lazy dog.", 4);

// 2. Model-agnostic drop-in for chars / 4 (~8.9% WAPE) + cross-model spread:
let quick = tokens("hello world");
let spread = tokens_range("hello world 中文🚀"); // (low, median, high) across 10 frontier families

// Zero-alloc streaming + O(1) resume from a known raw-prefix token count:
let mut stream = counter.stream();
stream.push("hello ");
stream.push("world");
assert_eq!(stream.tokens(), counter.with_mode(Mode::Full).tokens("hello world"));
let mut resumed = counter.resume("hello ", 1).unwrap();
resumed.push("world");

// O(1) associative Fragment monoid + parity-invariant averaged_tokens:
let frag = counter.prepare("hello ").join(counter.prepare("world")).unwrap();
assert_eq!(frag.tokens(), stream.tokens());
let stable = frag.averaged_tokens();

// Chat message lists (zero heap allocations):
let chat = counter.chat_tokens([
    Message::new("system", "Be concise."),
    Message::new("user", "Explain BPE in one sentence."),
]);

// Metadata-only multimodal token accounting (~5–10 ns, no image/audio decoding):
let img = media::Profile::new("gpt-6-astra")?
    .count(media::Part::Image { width: 2048, height: 2048, detail: media::Detail::High })?;
assert_eq!(img.image, 3000);
# Ok::<(), Box<dyn std::error::Error>>(())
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
st = est.resume("System prompt.\n", known_tokens=3)         # O(1) resume (70 ns/push in abi3)
tl.tokens("hello world")                                    # model-agnostic chars/4 drop-in (~8.9%)
tl.tokens_range("hello world 中文🚀")                       # (low, median, high) across 10 models
tl.MediaEstimator("gpt-6-astra").image(2048, 2048, "high")  # 3000 image tokens (metadata-only)
```

```js
import { Estimator, MediaEstimator, tokens, tokensRange } from "tocolo-light";
// Or for 191 KiB gz9 edge bundles (Cloudflare Workers / Vercel Edge):
// import { tokens } from "tocolo-light/universal";

const est = new Estimator("claude");                        // ~1.3–2.6% WAPE, sync in Node & browsers!
est.truncate(longText, 512);
est.chatTokens([{ role: "user", content: "Hello!" }]);
tokens("hello world");                                      // model-agnostic chars/4 drop-in (~8.9%)
tokensRange("hello world 中文🚀");                          // { low, median, high } across 10 models
new MediaEstimator("google/gemini-3-flash-preview").video(320, 176, 10_000, "auto", true);
```

See [docs/bindings.md](docs/bindings.md) for C, C++, Python, JS/TS/WASM, Go,
Swift, Ruby, Java, Kotlin, and C#/.NET examples and local build instructions.

## Untouched Held-Out Benchmarks (`policy19` & Agent Panels)

All timings are balanced fresh-process medians (`o200k` vs pinned `tocolo
v2.1.0` on Apple Silicon). Error is token-weighted absolute percentage error
(WAPE). All **26/26 families** (19 exact + 7 closed-source proxies against live
`tocolo v2.1.0`) stay below **5% WAPE** on both `everyday` and `longform`:

| Panel / Workload | WAPE (Exact19) | WAPE (Proxy7) | First-Pass | Cold (+32 MiB) | Warm | Speedup vs Exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `policy19/everyday` (`13,169` texts, `Selective`) | **2.59%** (max 3.00%, 19/19 ≤5%) | **2.52%** (7/7 ≤5%) | 284 ns | 269 ns | 258 ns | **19.4× – 21.1×** |
| `policy19/everyday` (`Universal` no-arg) | **7.56%** (All26: **8.89%**, `chars/4`: 34.2%) | **12.27%** | ~220 ns | ~220 ns | ~221 ns | **~25×** |
| `policy19/longform` (`309` docs, `Selective`) | **1.90%** (max 3.10%, 19/19 ≤5%) | **1.96%** (7/7 ≤5%*) | 2.69 µs | 2.61 µs | 2.36 µs | **286× – 337×** |
| Blind agent `fresh` (`138` histories, `Selective` / `Full`) | **1.38%** (`0 >10%`, `0 FF@5%`) / **1.00%** | — | ~5–8.0 µs | — | ~5–8.0 µs | **45×+** |
| Agent `shapes` (`928` histories, `Selective` / `Full`) | **1.33%** (`0 FF@5%`) / **1.05%** | — | ~5–8.0 µs | — | ~5–8.0 µs | **45×+** |
| Agent `confirm` (`1,536` histories, `Selective` / `Full`) | **1.33%** (`-0.04%` bias, `0 FF@5%`) / **1.03%** | — | ~5–8.0 µs | — | ~5–8.0 µs | **45×+** |

*\*`grok` (`grok-4.7`) scores **2.38% WAPE (`+0.46%` bias)** on `policy19/longform`
and **3.50%** on `policy19/everyday` against live `tocolo v2.1.0` (`grok.rs`).
See [docs/accuracy.md](docs/accuracy.md) for full exact-19 vs proxy-7 tables and
empirical budget-margin guidance.*

### Modes

| Mode | Scored Payload | Best For |
| --- | --- | --- |
| **`Selective`** (default) | Short words/tris `<= 512 B`, exact `<= 4 KiB`, `4 / 16 / 24 KiB` | Default general, chat, and agent workloads |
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
