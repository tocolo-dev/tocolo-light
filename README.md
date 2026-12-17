# Tocolo Light

Estimate raw-text tokens locally with a reusable, model-aware counter. A
small Rust core scores patterns in the input. It has zero third-party
dependencies, runs without `std`, allocates nothing per count and needs no
tokenizer files, model weights, network access or credentials.

## New Rust estimator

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
The [CPU energy comparison](docs/energy.md) measures both choices against
Tocolo, TokenX, length rules and experimental sample budgets.
The [boundary experiments](docs/boundaries.md) explore learning from
individual token starts and test new Rust scoring rules on 19 families.
The [stride comparison](docs/stride.md#all-three-gpt-4o-mixtures) covers
100,270 GPT-4o inputs. Two lab prototypes reduced error and CPU energy
relative to their Fast and Balanced counterparts. A separate
[19-family test](docs/stride.md#can-tokenizers-share-a-correction)
checks the cost of switching models on every call.
The [cross-family study](docs/panel.md) checks 13,712 additional texts
against 19 independently verified tokenizer references. It compares
time, CPU energy, weighted error and individual misses for each method.
The [language coverage study](docs/languages.md) shows where these
results break down across 204 language and script combinations.
With additional training, the [multilingual experiments](docs/world.md)
cut weighted error to 1.88% on 109,428 unseen Wikipedia paragraphs.
The same study examines the best possible accuracy from length alone.
The [application test](docs/four.md) compares the latest Rust candidates,
Tocolo, TokenX, ToCount, TokenEstimate and ZLogic on 30,261 commands,
messages and serialized tool definitions.
The [short-request experiment](docs/pieces.md) tries a dictionary of
common token pieces. Switching to it through 64 bytes achieved 3.33%
weighted error on 44,911 new texts and a median 15.2× speedup vs Tocolo.
The [command study](docs/commands.md) tests improved handling of
decomposed accents, repeated whitespace and box drawing characters.
See [adapter measurements](docs/distribution-lab.md) for Python and
JavaScript call costs, package sizes and model switching.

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
