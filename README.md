# Tocolo Light

Estimate raw-text tokens locally with a reusable, model-aware counter. A
small Rust core scores patterns in the input. It has zero third-party
dependencies, runs without `std`, allocates nothing per count and needs no
tokenizer files, model weights, network access or credentials.

**Start with balanced mode.** It scores at most 1,024 UTF-8 payload bytes.
On 6,082 independent texts across 19 exact local tokenizer references,
balanced had **5.22% token-weighted absolute error**, versus **36.16%** for
rounding the Unicode character count up after dividing by four. The evaluation
is heavily multilingual. Across 29,748 separate English prompts and replies,
the same comparison was **5.66%** versus **17.33%**. Short questions and
unusual formats are harder.
[See the data, tails and limitations.](docs/accuracy.md)

This is a local 0.1.0 prototype derived from Tocolo 2.1.0. It has its own
repository, CLI, APIs and artifacts. Package names are provisional.

## Try it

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

## Choose a mode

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

On those English prompts and replies alone, the median Rust run averaged
183 ns per balanced count, 16 ns per tiny count and 3,082 ns per exact Tocolo
count. The [head-to-head comparison](docs/tokenx.md) uses only `o200k_base`
for both libraries. Balanced had 5.38% error on English inputs and TokenX
had 6.14%. TokenX led on its own nine examples and narrowly on long technical
documents. See [timing methodology](docs/benchmarks.md) for all three runtimes.

In [accelerated Python](docs/bindings.md#python) on the same English texts,
the inline character rule took 33 ns per string. Tiny took 75 ns and
balanced took 217 ns. Reuse the estimator to avoid model lookup on each call.

Use tiny for rough screening, fast for a live preview and full for more
consistent treatment of mixed sections. If a decision depends on a hard
context limit, count with the target tokenizer. All modes estimate **raw text
only**. They exclude chat templates, tools, images, audio and provider billing
rules. Light does not produce token IDs, boundaries or guaranteed bounds.

## Rust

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
  [CPU measurements](docs/benchmarks.md) and a [TokenX comparison](docs/tokenx.md).
- [Verification and release notes](docs/releasing.md) for future distribution.

```sh
cargo test --workspace --locked --offline
cargo run --release --locked --offline --example speed
```

The local Git tag `tocolo-base-2.1.0-aeb5862` preserves the starting point.
The calibration lab can reconstruct that reference from Git history under
`target/`. Ordinary builds use only the committed Light sources and tables.

[MIT license](LICENSE) · [Attribution](NOTICE)
