# Tocolo Light

Estimate raw-text tokens locally with a reusable, model-aware counter. The
Rust core has zero third-party dependencies, runs with `#![no_std]` and
`#![forbid(unsafe_code)]`, allocates nothing per count, and needs no tokenizer
files, model weights, network access, or credentials.

Use full Tocolo with a supported exact tokenizer for one final prompt or a hard
context limit. Light saves 19×–337× on first-pass and warm throughput when
screening candidates, previewing long contexts, tracking growing agent turns
with `Stream::resume`, or splicing cached prompt fragments with `Fragment`.

## Unified v3 estimator

**`tocolo_light::v3` is the unified all-26 (+ `Universal`) engine** (default
mode `Mode::Selective`). Every mode, streaming session, and fragment shares one
L2-resident architecture across all 26 model families (19 exact + 7 frontier
proxies) plus a zero-disk-cost model-agnostic `Profile::Universal` frontier
median:

- **192 KiB active long-text working set** (`64 KiB Pair2 + 64 KiB Four64 +
  64 KiB` shared `FOUR_TAGS`), **`6.39 MiB`** total compiled `v3` tables across
  all 27 profiles (down from `13.09 MiB`), single-buffer `GROUP=64` grouped
  reads, `mix24` (`24 KiB`) sampling above `128 KiB`, and 0-ns-overhead
  embedded uniform-run protection.
- **Compact short-text precision (`<= 512 B`)**: `Words128K` space-delimited
  segment lookup (`<= 128 B`) + `ShortTri32` residual tier (`<= 512 B`) keep
  short prompts accurate without bloating the long-text hot path.
- **Standalone `< 10 MiB` crate & `< 8 MiB` full-`v3` Browser WASM**: lossless
  MST compression (`TLV3` v3 + `TLV2` v1) keeps the standalone `.crate`
  (`v1 + v2 + v3`) at **9.23 MiB** (under crates.io's 10 MiB cap), and compact
  `v1` tables on `wasm32` bring the full `v1 + v3` WASM binary to **7.21 MiB**
  — cleanly under V8's 8 MiB main-thread sync-compile limit so **both Node and
  browsers ship full all-26 + `Universal` `v3` synchronously**.
- **No-arg drop-in replacement for `chars / 4`**: `v3::tokens(text)` /
  `tokens_v3(text)` / `tokensV3(text)` / `tocolo-light --v3` runs in **283 ns
  first-pass / 255 ns warm** (`19.5×–21.4×` faster than full Tocolo) and scores
  **8.87% / 9.66% WAPE** on untouched held-out `policy19/everyday` (vs
  **34.20% / 33.55%** for `chars / 4`, within **0.8%** of the omniscient
  cross-model Oracle floor) and **16.86% / 14.26%** on `longform` (vs
  **63.42% / 61.91%** for `chars / 4`).
- **Model-aware precision (`1.2%–2.8%` WAPE) & first-pass speed**: Pass any
  model ID, 1-word provider shorthand (`"gpt"`, `"claude"`, `"gemini"`,
  `"llama"`, `"qwen"`, `"grok"`, `"deepseek"`, `"mistral"`, `"glm"`, `"kimi"`,
  `"cohere"`), or `Estimator::for_model` / `--loose` for future snapshots.
  On untouched held-out `policy19` (`o200k` balanced fresh-process medians vs
  full Tocolo 2.1.0):
  - **`everyday` (13,169 texts)**: **2.76%** Exact19 (`19/19 <= 5%`, max 3.15%)
    & **2.71%** Proxy7 (`7/7 <= 5%`) in **284 ns first-pass / 269 ns cold
    (+32 MiB) / 258 ns warm** (**19.4×–21.1×** faster than full Tocolo
    `5.52 µs`). `Mode::Fast` runs in **180 ns first-pass / 166 ns warm**
    (**30.7×–32.9×**) with `19/19` & `7/7 <= 5%`.
  - **`longform` (309 docs)**: **2.18%** `Selective` (`19/19 <= 5%`, max 3.10%,
    92.4% within-5%) / **1.93%** `Balanced` (`96.0%` within-5%) in **2.69 µs
    first-pass / 2.61 µs cold / 2.36 µs warm** (**285×–337×** faster than full
    Tocolo `769 µs`). Proxy7 averages **2.28%** (`6/7 <= 5%`, with `grok` at
    `6.15%` / `-6.11%` bias on Chinese longform).
  - **Agent workloads (19 exact families)**: `coding/rec` **1.31%** `Selective`
    (**0 `> 5%`**, **3.58 µs first-pass / 3.03 µs warm**, **65×–72×** vs full
    Tocolo) and **0.44%** `Full` (`max 2.8%`); `search/rec` **1.22%** (`0 > 10%`,
    **10.67 µs first-pass / 9.50 µs warm**, **157×–203×** vs exact Tocolo and
    **40×–43×** vs Tocolo's sampler); `code/plain` **1.78%** (**4.97 µs
    first-pass / 4.65 µs warm**, **75×–80×** vs exact Tocolo).
- **Asymmetric APIs across Rust, C ABI, and all 9 bindings**:
  - `Stream` (40 B) + O(1) **`Stream::resume`** (**1.7 ns** seed on 53 KiB
    prefix; **555 ns** per 2 KiB agent update vs `2.81 µs` exact; try
    `examples/append.rs`).
  - `Fragment` (64 B) O(1) associative monoid: **25.0 ns** 3-way `join`,
    **26.8 ns** parity-invariant **`Fragment::averaged_tokens`**, **64.1 ns**
    53 KiB prompt `splice`.
  - Single-pass O(budget) `truncate` (**1.09 µs** on 53 KiB -> 512 tokens) and
    `chunks` (**23.2 µs**).
  [See the v3 architecture, benchmarks, and Cargo features.](docs/v3.md)

```rust
use tocolo_light::v3::{self, Estimator, Mode};

// Drop-in model-agnostic replacement for chars / 4:
let quick = v3::tokens("hello world");

// Simple provider shorthand or full model ID (or Estimator::for_model for dynamic names):
let counter = Estimator::new("claude").unwrap();
let result = counter.estimate("hello world");
assert_eq!(result.method, "tocolo-light-v3");
let prefix = counter.truncate("The quick brown fox jumps over the lazy dog.", 4);

// Zero-alloc streaming + O(1) resume from a known raw-prefix token count:
let mut stream = counter.stream();
stream.push("hello ");
stream.push("world");
assert_eq!(stream.tokens(), counter.with_mode(Mode::Full).tokens("hello world"));
let mut resumed = counter.resume("hello ", 1).unwrap();
resumed.push("world");

// O(1) associative Fragment monoid + parity-invariant averaged_tokens:
let f = counter.prepare("hello ").join(counter.prepare("world")).unwrap();
assert_eq!(f.tokens(), stream.tokens());
let stable = f.averaged_tokens();
assert!(stable >= 2);
```

```sh
cargo run --release --locked --offline -- --v3 'hello world'
cargo run --release --locked --offline -- --v3 --model claude --json 'hello world'
cargo run --release --locked --offline -- --v3 --loose --model gpt-6-mini-2027 'hello world'
cargo run --release --locked --offline -- --v3 --model claude --truncate 512 --file doc.txt
printf '%s\n' '{"role":"user","content":"Show the diff."}' | cargo run --release --locked --offline --example append -- claude
```

Historical cache, first-pass, and growing-agent studies that led to this unified
architecture remain documented in [docs/first-pass.md](docs/first-pass.md),
[docs/agent-counting.md](docs/agent-counting.md), and
[docs/release-assessment.md](docs/release-assessment.md).

## Rust v2 estimator

**Use v2 Balanced for general counting or Fast for frequent updates.**
Balanced is the default in `tocolo_light::v2`. On 38,633 held-out inputs, its
token-weighted absolute error was **3.34%** across 19 exact local reference
tokenizers. V1 Balanced had 5.91% and Unicode characters divided by four
had 32.39%. Inputs include prompts, replies, multilingual Q&A, source code,
serialized function calls and schemas, JSON and CSV.

On one Apple silicon Mac, the GPT-4o mix averaged **96 ns per warm call**,
**21.6× faster** than regular Tocolo, with **3.67%** token-weighted error.
Fast took 59 ns with 4.19% error. The estimates can miss by more than 5%
on individual texts. For GPT-4o inputs with at least 20 tokens, 75.9% of
Balanced estimates landed within 5% of the reference.
[See the benchmarks, decision guide and failure cases.](docs/v2.md)

```rust
use tocolo_light::v2::{Estimator, Mode};

let counter = Estimator::new("gpt-4o").unwrap();
let result = counter.estimate("hello world");
assert_eq!(result.tokens, 2);
assert_eq!(result.method, "tocolo-light-v2");
let quick = counter.with_mode(Mode::Fast);
assert_eq!(quick.tokens("123456"), 2);
```

```sh
cargo run --release --locked --offline -- --v2 --model gpt-4o --json 'hello world'
```

V2 is opt-in through Rust and the CLI. The existing top-level Rust API,
the CLI without `--v2` and all language bindings keep their v1 behavior.
This local prototype is separate from Tocolo. No packages have been published.

## Research preview

The [two-mode Rust preview](docs/preview.md) learns how often tokens start
in the middle of a short sequence of bytes. Fast reads up to four bytes
of context per step. Balanced sees six. Both borrow UTF-8 and share
integer tables. The preview also has an append-only session and
[estimates for media metadata](docs/media-lab.md).

On [13,169 new everyday texts](docs/policies.md), Fast averaged
**2.64% weighted error** and Balanced **1.91%**. Both stayed below 5%
for each of 19 locally verified tokenizer families. On 309 separate
long Chinese contexts, Balanced stayed below 5% for all 19. Fast
met that accuracy target for 12. These are raw-text estimates.

The [opt-in Selective build](docs/selective.md) met both targets of
10× speed and at most 5% weighted error on all 19 families in both
tests. It used the same 21 MiB of tables as Balanced. On everyday
inputs it took 191 ns per call at 2.33% error and used an estimated
1.43 CPU joules per million calls. The benchmarks use ready Rust
counters on one Apple M5 Max.

In the prepared checkout on the test Mac, try the standalone Rust build.

```sh
printf '%s' 'Please summarize this report and list three next steps for me.' | dist/research/selective/bin/light-o200k --selective
```

The candidate uses [synthetic training](docs/confirm.md) alongside
real text. On a separate test of 2,601 math problems,
solutions, API fragments and emoji sequences, Fast was **21.3×**
as fast as regular Tocolo and Balanced **11.0×**. These are medians
of paired speed ratios across the same 19 tokenizers on one
Apple M5 Max. Fast exceeded 10× on all 19 families, Balanced on 16.

| Rust counter on math, API and emoji | Weighted error | ns per call | CPU µJ per call |
| --- | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 28.69% | ~0.68 | ~0.0041 |
| Unicode characters ÷ 4 | 31.36% | 11.3 | 0.093 |
| Candidate Fast | 2.98% | 83.4 | 0.644 |
| Candidate Balanced | 2.87% | 160.7 | 1.169 |
| Regular Tocolo | 0% | 1,832 | 10.619 |
| Sampled Tocolo | 0% | 1,798 | 10.686 |

Weighted error sums absolute misses, divides by actual tokens and
averages across families. Of the counts with at least 20 actual
tokens, 84.45% of Balanced estimates landed within 5%. Use an exact
tokenizer to enforce a hard limit. On [832 intact documents](docs/documents.md)
the same methods averaged 3.86% for Fast and 2.52% for Balanced.
The [earlier revision](docs/field.md) reached 3.02% and 2.62% on
42,343 programming, SQL and translated texts.

Inspect the measurements in the checkout with Python 3.10 or newer.
The [scorecard](lab/scorecard.py) uses only saved aggregate results.

```sh
python3 lab/scorecard.py
python3 lab/scorecard.py --test everyday --pareto
python3 lab/scorecard.py --test documents --family o200k --hardware
python3 lab/scorecard.py --caller node --relative tokenx
python3 lab/budget_card.py --test documents --band 10
```

In the prepared checkout, [compare your own text](docs/research.md#try-a-workload-in-the-prepared-checkout)
with the pinned tokenizer. The worker reads one JSON string per line
and reports aggregate accuracy locally.

The [budget replay](docs/budgets.md) checks whether a text would
fit a chosen token budget. On 15,808 document and tokenizer pairs
at 8,192 tokens, characters divided by four made 2,744 wrong decisions.
Selective made 215. Adding an exact check within 10% of the limit
left one mistake and reduced throughput to 7.1× regular Tocolo
on the four timed families. Always use the actual tokenizer for a
strict limit.

This private build needs separate calibration files. It leaves the V1
and V2 APIs intact. The [experiments with larger tables](docs/suffix.md)
and [script-specific choices](docs/policies.md) run in their own
benchmark programs. The [research guide](docs/research.md) covers
the full sequence of experiments, other libraries, CPU energy, thread
pools, language bindings and limitations.

## Existing v1 estimator

**Start with balanced mode in v1.** It scores at most 1,024 UTF-8 payload bytes.
On 6,082 independent texts across 19 exact local tokenizer references,
balanced had **5.22% token-weighted absolute error**, versus **36.16%** for
rounding the Unicode character count up after dividing by four. The evaluation
is heavily multilingual. Across 29,748 separate English prompts and replies,
the same comparison was **5.66%** versus **17.33%**. Short questions and
unusual formats are harder.
[See the data, tails and limitations.](docs/accuracy.md)

This is a local 0.1.0 prototype derived from Tocolo 2.1.0. It has its own
repository, CLI, APIs and artifacts. Package names are provisional.

## Try v1

With Rust 1.91 or newer, from the repository root, run

```sh
cargo run --release --locked --offline -- --model gpt-4o --json 'hello world'
```

```json
{"tokens":2,"quality":"estimate","method":"tocolo-light-v1","family":"o200k","mode":"balanced","sampled_bytes":11,"total_bytes":11,"sampled":false}
```

```sh
printf '1234567890' | target/release/tocolo-light --model qwen3
target/release/tocolo-light --mode fast --file README.md --json
target/release/tocolo-light --families
```

The CLI reads one quoted argument, a UTF-8 file, or all of stdin, including
trailing newlines. Use `--` before text beginning with a dash. Unknown names
and invalid text produce an error. The default profile is `o200k`.

For the **offline playground**, open `dist/tocolo-light.html` after building
the [JavaScript package](docs/bindings.md). Switch families and modes or paste
a document. Saved tokenizer counts apply only to the unedited examples with
an exact local reference.

## Choose a v1 mode

| Mode | Maximum scored payload | Multilingual error | English error | Long technical error | 16 KiB ASCII |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 32 bytes | 10.40% | 13.44% | 12.30% | 12 ns |
| `fast` | 256 bytes | 6.94% | 7.38% | 6.78% | 195 ns |
| **`balanced`** | **1,024 bytes** | **5.22%** | **5.66%** | **3.97%** | **566 ns** |
| `full` | All bytes | 5.03% | 5.23% | 1.85% | 6,118 ns |
| Characters / 4 | All characters | 36.16% | 17.33% | 14.52% | 524 ns |

Errors are sums of absolute differences divided by total reference tokens.
Timings are warm Rust medians for `gpt-4o` on one Apple silicon Mac. An exact
Tocolo count took 25.52 µs on that 16 KiB input. Dividing a **known** length
by four took about half a nanosecond in the same loop. For short inputs, even
tiny does appreciably more work. File I/O, validation and conversion in some
bindings still take time proportional to input length.

The [paired benchmark](docs/tocolo.md) compares the length rule, Light,
regular and sampled Tocolo, and TokenX on identical inputs. For the
`o200k_base` reference alone, Balanced had 5.38% error on English texts
and TokenX had 6.14%. TokenX led on its nine examples and narrowly beat
Balanced on technical documents. Light Full had the lowest error among the
four Light modes and TokenX on the technical set.

See [TokenEstimate, ToCount and ZLogic](docs/peers.md) for comparisons
in Go, Python, Node and Rust. Two differences matter when choosing a
method. ToCount’s direct linear estimate costs less than Balanced in Python.
On Chinese XQuAD text with Kimi K2, TokenEstimate had 11.39% error
and Balanced had 18.26%. Full had 18.11% in this case.

Tocolo’s default sampler counts these short inputs in full. For multi-megabyte
documents it can trade more processing time for lower error than Balanced.
See [Node, Python and Rust timings](docs/tocolo.md) for the cost by input
size and [fixed-length measurements](docs/benchmarks.md) for the startup
and binding overheads. Reuse the estimator to avoid model lookup on each call.

Use tiny for rough screening, fast for a live preview and full for more
consistent treatment of mixed sections. If a decision depends on a hard
context limit, count with the target tokenizer. All modes estimate **raw text
only**. They exclude chat templates, tools, images, audio and provider billing
rules. Light does not produce token IDs, boundaries or guaranteed bounds.

## Rust v1

```rust
use tocolo_light::{Estimator, Mode};

let counter = Estimator::new("gpt-4o").unwrap();
let result = counter.estimate("hello world");
assert_eq!(result.tokens, 2);
assert_eq!(result.family.name(), "o200k");
assert!(!result.sampled());
let quick = counter.with_mode(Mode::Tiny);
assert_eq!(quick.tokens("123456"), 2);
```

From another local Rust project, use a path dependency on this checkout.
Resolve a model once and reuse the counter. It is safe to share between threads.

```toml
[dependencies]
tocolo-light = { path = "../tocolo-light" }
```

## What is included

- [26 calibrated profiles](docs/models.md) route 415 IDs from the pinned Tocolo
  catalog. Seven profiles follow reconstructed or proxy counters. A model name
  alone cannot establish parity with a hosted API.
- [Bindings and local builds](docs/bindings.md) for C, C++, Python, JavaScript,
  TypeScript, WebAssembly, Go, Swift, Ruby, Java, Kotlin and C#.
- [Scoring design](docs/method.md), [calibration and evaluation](lab/README.md),
  [processing costs](docs/tocolo.md) and a [TokenX comparison](docs/tokenx.md).
- [Verification and release notes](docs/releasing.md) for future distribution.

```sh
cargo test --workspace --locked --offline
cargo run --release --locked --offline --example speed
```

The local Git tag `tocolo-base-2.1.0-aeb5862` preserves the starting point.
The calibration lab can reconstruct that reference from Git history under
`target/`. Ordinary builds use only the committed Light sources and tables.

[MIT license](LICENSE) · [Attribution](NOTICE)
