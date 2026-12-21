# Tocolo Light

**Research branch.** Use full Tocolo with a supported exact tokenizer for
one final prompt or a hard context limit. Light can save work when screening
many candidates or previewing long contexts. The Rust-only
[Pair128 experiment](examples/pair128.rs) borrows 128 KiB of coefficients
for one tokenizer family. Packs stay local. Existing defaults and bindings
are unchanged.

[When Light is worth using](docs/first-pass.md#would-i-release-light) ·
[Try a growing request in Rust](docs/agent-counting.md#try-a-growing-request-locally) ·
[Compare the same inputs](docs/agent-counting.md#how-to-compare-the-timings)

For [growing agent requests](docs/agent-counting.md), keep a checkpoint
and count just the new text. Across [19 tokenizer profiles](docs/agent-counting.md#does-one-training-recipe-work-for-19-profiles)
on 128 held-out coding issues, weighted error on new tokens was 1.28%
in compact JSON and 1.40% on the same updates as literal text. Adding
bytes divided by four gave 19.90% and 17.72% error. For [128 search
histories](docs/agent-counting.md#would-this-work-for-a-search-agent)
the same rolling estimator had 2.79% and 3.28% error. These are
averages. Use the full exact stream to enforce a hard limit.

On [32 of the longer coding histories](docs/agent-counting.md#how-fast-are-the-new-scores-on-held-out-issues),
updates took **408–489 ns** with 1.02–1.51% error, compared with
10.3–11.7 µs for full Tocolo's exact stream. Across five profiles,
sampling the history once and reading every new byte gave **23–29×**
speed over the exact stream for a complete eight-turn session.
Obtaining an exact initial count first reduced that advantage to
**1.38–1.58×**. These measurements exclude loading the counter.

On [96 complete agent requests](docs/agent-counting.md#what-does-one-long-request-cost-in-rust)
across four profiles, Pair128's first pass was **63–199× faster**
than exact Tocolo and 19–81× faster than its default sampler on
an Apple M5 Max with the counters already loaded. Weighted error
was 2.68%, compared with 1.24% for the
sampler and 20.53% for byte length divided by four. **46 of 384**
individual estimates missed by over 5%. Even after 32 MiB of
[unrelated memory reads](docs/agent-counting.md#what-if-the-caller-only-has-one-request),
Light retained a 10× advantage over exact counting on every request
and profile in this test.

For [a yes or no budget decision](docs/agent-counting.md#do-fewer-budget-checks-actually-save-time),
the cost of checking flagged requests with full Tocolo often erased
Light's advantage over keeping an exact stream. Use the timing for the
task your application actually performs.

On an Apple M5 Max, [Pair128 in Rust](docs/first-pass.md#how-fast-is-the-integrated-rust-counter)
averaged 181 ns per post on the first pass over 768 forum posts for GPT-5.5.
The older 36 MiB estimator took 828 ns and exact counting took 4,389 ns.
Their respective weighted absolute errors were 2.23%, 1.27% and 0%.
These times exclude construction. Across four longer workloads and 19
tokenizer profiles the new counter averaged 2.62% weighted error. A
single request can miss by much more. [Short questions](docs/first-pass.md#where-the-small-scorer-makes-mistakes)
are a weak spot. See the [cache, energy and sampling results](docs/first-pass.md),
[lab instructions](lab/cache/README.md) and [earlier release assessment](docs/release-assessment.md).

Estimate raw-text tokens locally with a reusable, model-aware counter. The
default Rust core scores patterns in the input. It has zero third-party
dependencies, runs without `std`, allocates nothing per count and needs no
tokenizer files, model weights, network access or credentials.

## Unified v3 estimator

**`tocolo_light::v3` is the new unified all-26 (+ `Universal`) frontier engine**
(default mode `Mode::Selective`, 13.09 MiB compiled RAM across all 26 model
families plus a zero-disk-cost model-agnostic `Universal` frontier median —
2.27 MiB smaller than `v2`, powered by shared-tag full-rank `Pair + Tri + Four`
with scale-invariant relative Huber-IRLS and a hoisted-multiply single-load
bit-packed Rank-5 `Six` basis).

- **No-arg drop-in replacement for `chars / 4`**: `v3::tokens(text)` /
  `tokens_v3(text)` / `tokensV3(text)` / `tocolo-light --v3` runs in **456 ns**
  and achieves **8.03% / 8.25% WAPE** on held-out `policy19/everyday` (vs
  **34.05% / 33.39%** for `chars / 4` — **4× more accurate**, within **0.7%** of
  the theoretical cross-model Oracle floor) and **15.51% / 13.43%** on
  `longform` (vs **62.10% / 60.86%** for `chars / 4`).
- **Model-aware precision (~2% WAPE in < 450 ns)**: Pass any exact model ID or
  1-word provider shorthand (`"gpt"`, `"claude"`, `"gemini"`, `"llama"`,
  `"qwen"`, `"grok"`, `"deepseek"`, `"mistral"`, `"glm"`, `"kimi"`, `"cohere"`),
  or use never-crash prefix resolution (`Estimator::for_model` / `strict=False`
  / `--loose`) for future model snapshots. On held-out `policy19`, `v3` hits
  **19/19 exact families ≤ 5% WAPE** on both everyday (**2.19%** `Selective` @
  **446 ns** / **1.99%** `Balanced` @ **554 ns**) and longform (**1.96%**
  `Selective` @ **5.35 µs** / **1.93%** `Balanced`, **all 19/19 ≤ 3.97%**,
  `Full` **1.52%** / 93.8% within-5%), **2.09% / 1.30%** on the 7 proxy
  families, **2.72%** on `read18`, and **3.10%** on `challenge10` (down from
  14.14% in `v2` and 56.44% for `chars / 4`).
- **Asymmetric developer APIs across all 10 languages**: handle-free
  zero-allocation `v3::Stream` (40 B) and O(1) associative `v3::Fragment` (64 B,
  **40.0 ns** join, **132 ns** 53 KB prompt splice), single-pass O(budget)
  `truncate` (**2.25 µs** on 53 KB → 512 tokens) and `chunks`, plus full
  additive `v3` parity across CLI (`--v3`, `--loose`, `--fits`, `--truncate`)
  and all 9 language bindings.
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
let mut stream = counter.stream();
stream.push("hello ");
stream.push("world");
assert_eq!(stream.tokens(), counter.with_mode(Mode::Full).tokens("hello world"));
```

```sh
cargo run --release --locked --offline -- --v3 'hello world'
cargo run --release --locked --offline -- --v3 --model claude --json 'hello world'
cargo run --release --locked --offline -- --v3 --loose --model gpt-6-mini-2027 'hello world'
cargo run --release --locked --offline -- --v3 --model claude --truncate 512 --file doc.txt
```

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
