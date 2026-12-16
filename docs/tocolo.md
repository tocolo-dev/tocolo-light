# Processing cost of Tocolo Light, Tocolo and TokenX

For 29,748 distinct [English prompts and replies](tokenx.md#english-prompts-and-responses),
**TokenX took 22.0× the time of Light Balanced** in Node.js.
Regular Tocolo took 6.33× and its default sampled API took
9.22× the time of Balanced. Token-weighted error was
5.38% for Balanced, 6.14% for TokenX and 18.80% for the length rule.

See [the other estimators](peers.md) for Go, ToCount’s direct formula
and the comparison with ZLogic before and after calibration.

## Same JavaScript strings

Warm nanoseconds per text in Node v22.17.0. Smaller is better. Multipliers
divide the row's elapsed time by the named baseline. CPU time sums all threads.
Each timing is the median of three process medians. Each process timed 11
batches and divided each batch time by its number of texts.

| Method | Elapsed ns | CPU ns | vs length / 4 | vs Balanced | Error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Length / 4 | 3.88 | 3.88 | 1.00× | 0.01× | 18.80% |
| Light Tiny | 212.30 | 212.12 | 54.7× | 0.51× | 11.66% |
| Light Fast | 310.87 | 310.71 | 80.1× | 0.75× | 6.77% |
| Light Balanced | 416.82 | 416.57 | 107× | 1.00× | 5.38% |
| Light Full | 539.69 | 539.20 | 139× | 1.29× | 4.98% |
| Tocolo regular | 2,640.32 | 2,639.84 | 680× | 6.33× | 0.00% |
| Tocolo sampled | 3,844.82 | 3,852.43 | 990× | 9.22× | 0.00% |
| TokenX | 9,181.37 | 9,170.16 | 2,365× | 22.0× | 6.14% |

The length rule rounds `text.length / 4` up. Its 3.51–6.74 ns process
medians include the JavaScript loop and call. Ratios against this very small
denominator vary with the runtime. TokenX cost 3.48× as much as
regular Tocolo and 2.39× as much as its sampled API here.

**Every default sampled call in this English set performed a full count.**
Tocolo 2.1.0 needs a budget larger than 32 windows of 1,024 bytes.
With its 25% cap, it counts the entire input through 131,075 UTF-8 bytes.
We checked both sides of that boundary. Longer texts can also fall back.
The sampled API returns extra information, including a nominal 95% interval.
Regular `gpt-4o` text counting uses the exact local `o200k_base` tokenizer.

**First use in Node.** Import, initialization and one `hello world` count
took 1.86 ms for TokenX, 3.85 ms for Light Balanced,
19.03 ms for regular Tocolo and 18.68 ms for its sampled API.
These medians cover 11 fresh processes per method, excluding Node startup.
The OS file cache can stay warm. This cost matters for short-lived programs.

## How content changes the comparison

Elapsed microseconds per call in Node. The ratio is TokenX time divided by
Balanced time. Errors divide the sum of absolute misses by the total reference
tokens (WAPE). They describe the set as a whole. See [individual text errors
and sources](tokenx.md).

| Inputs | Texts | Balanced | Full | Regular | Sampled | TokenX | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 29,748 | 0.417 | 0.540 | 2.640 | 3.845 | 9.181 | 22.0× |
| Multilingual | 6,082 | 1.229 | 1.370 | 13.721 | 14.604 | 12.021 | 9.78× |
| Technical | 268 | 2.582 | 11.857 | 45.766 | 42.462 | 256.552 | 99.4× |
| TokenX samples | 9 | 10.937 | 38.719 | 656.745 | 502.972 | 472.972 | 43.2× |
| TokenX holdout | 3 | 16.432 | 53.230 | 564.708 | 468.656 | 584.660 | 35.6× |

| Inputs | Length / 4 | Balanced | Full | TokenX | Regular | Sampled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 18.80% | 5.38% | 4.98% | 6.14% | 0.00% | 0.00% |
| Multilingual | 23.30% | 6.22% | 6.06% | 21.11% | 0.00% | 0.00% |
| Technical | 9.43% | 3.71% | 2.06% | 3.47% | 0.00% | 0.00% |
| TokenX samples | 39.83% | 5.48% | 3.60% | 3.50% | 0.00% | 0.00% |
| TokenX holdout | 3.44% | 3.24% | 3.02% | 7.54% | 0.00% | 0.00% |

TokenX had slightly lower error than Balanced on technical documents.
Full scored all the text and had lower error than both on that set. TokenX
led all Light modes on its nine examples. The multilingual set is dominated
by translated passages and questions. These rankings depend on the mix.

## Python and Rust on the English set

Warm nanoseconds per text. Python uses the inline `(len(text) + 3) // 4`.
Rust's `str::len()` gives a stored UTF-8 byte length. Counting Unicode scalar
values via `chars().count()` requires a scan. Each multiplier below uses
the **character** rule in its own language. TokenX runs in JavaScript.

| Method | Python ns | vs chars / 4 | Rust ns | vs chars / 4 |
| --- | ---: | ---: | ---: | ---: |
| Bytes / 4 | — | — | 0.49 | 0.01× |
| Characters / 4 | 37.93 | 1.00× | 40.31 | 1.00× |
| Light Tiny | 87.65 | 2.31× | 28.52 | 0.71× |
| Light Fast | 180.36 | 4.76× | 139.77 | 3.47× |
| Light Balanced | 228.44 | 6.02× | 244.78 | 6.07× |
| Light Full | 270.38 | 7.13× | 293.57 | 7.28× |
| Balanced with metadata | 812.37 | 21.4× | — | — |
| Tocolo regular | 2,241.39 | 59.1× | 3,213.33 | 79.7× |
| Tocolo sampled | 5,898.21 | 156× | 3,324.71 | 82.5× |
| tiktoken | 9,338.92 | 246× | — | — |

On this workload regular Tocolo used 9.81× Balanced's time
in Python and 13.1× in Rust. Sampling took
2.63× the regular time in Python and
1.03× in Rust. The Python wheel accelerates
`text_tokens`. Its `estimate_sampled` path encodes UTF-8, passes options over
the C interface and decodes JSON. Native Rust avoids this binding overhead.
Light's `tokens` returns an integer. Its metadata row uses `estimate`. The
tiktoken comparison also constructs token IDs.

## When Tocolo actually samples

The size sweep joins the English strings with blank lines. Each size uses
nonoverlapping whole blocks, trimming incomplete UTF-8 characters at the
edges and dropping the final partial block. Different sizes reuse the same
source text. The largest two sizes have few examples and are illustrative.

| Size | Texts | Full fallbacks | Payload¹ | Sampled error | 16 × 64 B error | Balanced error | Full error | TokenX error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 KiB | 720 | 720 | 100.00% | 0.00% | 3.87% | 4.29% | 2.49% | 2.39% |
| 128 KiB | 90 | 90 | 100.00% | 0.00% | 3.87% | 4.61% | 2.43% | 1.70% |
| 256 KiB | 45 | 0 | 25.00% | 0.74% | 4.06% | 5.03% | 2.43% | 1.62% |
| 1 MiB | 11 | 0 | 25.00% | 0.35% | 3.92% | 5.48% | 2.43% | 1.60% |
| 4 MiB | 2 | 0 | 12.50% | 0.45% | 9.26% | 8.45% | 2.58% | 1.50% |

¹ Payload is the share of input bytes inside Tocolo's default windows,
including full counts on fallback. The default adaptive sampler targets a
1% relative interval half-width. Actual errors may exceed the target.
The **16 × 64 B** variant fixes both strata limits at 16 and uses 64-byte
windows. That matches Balanced's nominal 1,024-byte budget. The two methods
select different windows and read extra context beyond their payloads.

Elapsed **microseconds** per document, including each binding's work. Compare
within a runtime. Native Rust here is single-threaded. Tocolo's installed
packages can use multiple cores.

| Input | Balanced | Full | Regular | Sampled | 16 × 64 B | TokenX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Node · 16 KiB | 10.940 | 31.570 | 121.011 | 128.963 | 106.856 | 455.946 |
| Node · 128 KiB | 69.784 | 238.284 | 342.097 | 336.999 | 213.379 | 3,256.246 |
| Node · 256 KiB | 140.684 | 477.957 | 597.806 | 565.143 | 372.655 | 6,823.257 |
| Node · 1 MiB | 674.121 | 2,061.841 | 1,780.068 | 1,700.102 | 1,138.011 | 31,764.034 |
| Node · 4 MiB | 2,204.292 | 8,065.688 | 6,714.000 | 4,823.771 | 4,045.375 | 137,089.521 |
| Python · 16 KiB | 1.088 | 11.092 | 97.714 | 102.325 | 88.810 | — |
| Python · 128 KiB | 0.748 | 81.707 | 167.769 | 201.902 | 91.503 | — |
| Python · 256 KiB | 0.715 | 161.823 | 278.609 | 284.132 | 99.556 | — |
| Python · 1 MiB | 0.671 | 644.239 | 698.678 | 697.697 | 145.492 | — |
| Python · 4 MiB | 0.680 | 2,998.208 | 3,239.375 | 1,272.927 | 241.328 | — |
| Rust · 16 KiB | 1.145 | 12.903 | 100.430 | 98.878 | 16.464 | — |
| Rust · 128 KiB | 0.751 | 101.431 | 759.196 | 769.444 | 16.042 | — |
| Rust · 256 KiB | 0.681 | 161.012 | 1,310.329 | 371.701 | 9.455 | — |
| Rust · 1 MiB | 0.580 | 634.667 | 5,284.727 | 1,463.383 | 6.055 | — |
| Rust · 4 MiB | 0.492 | 2,517.688 | 21,768.208 | 3,026.084 | 5.024 | — |

At **1 MiB**, elapsed time and CPU consumption can diverge. These values
are milliseconds per text. CPU includes parallel workers and runtime work.

| Method | Node elapsed | Node CPU | Python elapsed | Python CPU |
| --- | ---: | ---: | ---: | ---: |
| Light Balanced | 0.6741 | 0.6731 | 0.0007 | 0.0007 |
| Tocolo regular | 1.7801 | 9.9979 | 0.6987 | 8.5997 |
| Tocolo sampled | 1.7001 | 8.1960 | 0.6977 | 7.3144 |
| Tocolo 16 × 64 B | 1.1380 | 2.0450 | 0.1455 | 1.1443 |
| TokenX | 31.7640 | 33.2657 | — | — |

Light Balanced scores at most 1,024 payload bytes in a borrowed UTF-8 string.
The Python accelerator reused warm UTF-8 views. A first conversion can cost
linear time. The Node package validates the entire JS string, encodes
it into WebAssembly memory and clears that memory on return.
TokenX splits the complete string and applies rules to its segments.
See [the scoring method](method.md#work-budgets).

## Estimates built into regular Tocolo

A model can also use a proxy or reconstruction for **every** text. This is
independent of window sampling. The table times the usual integer API for
the same English inputs and the indicated model. The ratios divide Tocolo
time by the corresponding Light Balanced time. Times are nanoseconds.

| Model | Tocolo quality | Node Tocolo | Node Light | Ratio | Python Tocolo | Python Light | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen/Qwen3-8B | exact | 2,457 | 413 | 5.95× | 3,342 | 305 | 11.0× |
| Qwen/Qwen3-8B (no asset) | estimate | 2,454 | 413 | 5.94× | 3,319 | 302 | 11.0× |
| claude-sonnet-4-6 | estimate | 5,548 | 517 | 10.7× | 4,193 | 244 | 17.2× |
| claude-sonnet-5-5 | estimate | 1,876 | 431 | 4.36× | 1,519 | 232 | 6.55× |
| gemini-2.5-flash | estimate | 4,400 | 505 | 8.71× | 2,632 | 234 | 11.3× |

Without its tokenizer asset, Tocolo used the `o200k_base` proxy for Qwen3.
Against the local Qwen3 tokenizer the proxy had 4.41% error and
Light had 6.13%. The other estimated families have no independent
provider counts here. Agreement with their local approximations cannot
establish hosted accuracy.

## Reproducibility

- macOS-27.2.1-arm64-arm-64bit-Mach-O, Node v22.17.0, Koffi 3.5.0, CPython 3.13.1,
  tiktoken 0.14.0 and rustc 1.100.1 (20ddd0171 2026-11-25).
- Light 0.1.0, Tocolo 2.1.0 (`aeb5862095ad`) and
  [TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1).
  Node used the packed Light Wasm and Tocolo native packages and the published
  TokenX `estimateTokenCount` with default options. Python used the accelerated
  wheels. Rust compiled both libraries into one release binary.
- Each warm batch visits every text in order. Calibration doubles complete passes
  until at least 3 ms, then warms up again. Method order rotates between
  batches. Warm timing excludes setup, model loading, disk access and verification.
  Ratios use the snapshot values before table rounding. These are
  throughput measurements on one host. [Fixed-length measurements](benchmarks.md)
  come from separate runs.
- We compared every raw-text reference with tiktoken `encode_ordinary`,
  checked integer counts and sampling decisions across all three bindings
  and matched TokenX against the earlier [accuracy evaluation](tokenx.md)
  on the five shared sets. No timing inputs were used to fit the scorer.
- [Reproduction steps](../lab/README.md#paired-cost-comparison) and
  [aggregate results](tocolo-cost.json). Warm timing arrays contain the three
  process results in run order. P90 refers to batch averages within a
  process. The corpus, packages and per-text results stay local.
