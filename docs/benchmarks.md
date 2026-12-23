# CPU Time & Throughput Benchmarks

## Release audit on Apple M5 Max

The numbers below use the `e0773f2` Rust engine with a model selected.
The rest of this document records earlier experiments, including different
builds, input mixes and measurement protocols. Compare results within a run.

| Input | First traversal | After a 64 MiB sweep | Reuse | First-pass advantage over full Tocolo |
| --- | ---: | ---: | ---: | ---: |
| 13,169 everyday texts | 329 ns | 297 ns | 270 ns | 17.0× |
| 309 Chinese long documents | 4.17 µs | 3.90 µs | 3.64 µs | 170.7× |
| Long agent histories, 12 workload and family combinations | 10.82 µs | 10.63 µs | 8.67 µs | 53.0× median |

Times are per-input means inside each trial. Each measurement used eight
rotations of fresh processes, with preloaded input and initialized estimators.
The table reports medians and paired time ratios. The two document panels
use `o200k`. Agent results take the median over three workload types, four
families and 32 inputs per combination. Background builds were excluded.
The full reference is Tocolo `727ecc034567bf57aceb989735b300f9329d9856`
with four worker threads configured. This measures local processing time and
excludes startup and bindings. Reusing a known prefix has different costs.

## Historical measurements

### Asymmetric O(1) & Budget Primitives (Rust)

| Operation | Warm Latency | Notes |
| --- | ---: | --- |
| `Stream::resume` (53 KiB prefix) | **1.7 ns** | O(1) — reads only final 3 bytes |
| `Stream::push` (2 KiB agent turn) | **555 ns** | Bit-exact with `Mode::Full`, 40 B state |
| `Fragment::join` (3-way composition) | **25.0 ns** | O(1) associative 64 B monoid |
| `Fragment::averaged_tokens` | **26.8 ns** | Parity-invariant count |
| `Fragment::splice` (53 KiB prompt edit) | **64.1 ns** | Swap middle section in O(1) |
| `Estimator::truncate` (56 KiB -> 512 tokens) | **621 ns** | Adaptive stride-16 `score_contiguous_pf` O(budget) UTF-8 safe |
| `Estimator::chunks` (56 KiB -> 512 tok, ov=0) | **15.3 µs** | Zero-alloc iterator (`~3.7 GiB/s`) |
| `Estimator::chunks_with` (56 KiB -> 512 tok, ov=64, Word) | **26.3 µs** | Single-pass reverse parity-split overlap (`~2.0×` faster than binary search) |
| `ByteStream::push(&str)` (8×16 B mixed UTF-8) | **90.7 ns** | Direct UTF-8 fast path (`1.84×` faster, also accelerates `core::fmt::Write`) |
| `media::Profile::count` (image/audio/video) | **5–10 ns** | Pure integer metadata math |

### Single-Pass 11-Profile `tokens_range` (Rust / C ABI, `Selective`)

`tokens_range` computes `(low, median, high)` across `Universal` plus 10
frontier tokenizers (`o200k`, `claude-modern`, `gemma4`, `gemini4`, `llama4`,
`qwen4`, `deepseek`, `kimi`, `grok`, `mistral-large`) using a chunked
raw-window + 2-stream hit-list kernel (`~18 KiB` stack, zero extra ROM) that
hashes and probes shared `FOUR_TAGS` / `TRI_TAGS` / `WORD_QUADS` once and
sweeps each lane sequentially — 100% bit-exact with calling all 11 estimators
individually:

| Payload Size | 11× Individual Calls | Single-Pass `tokens_range` | Speedup |
| --- | ---: | ---: | ---: |
| `64 B` | 599 ns | **235 ns** | **2.55×** |
| `224 B` | 1,592 ns | **1,484 ns** | **1.07×** |
| `4 KiB` | 12.33 µs | **11.20 µs** | **1.10×** |
| `20 KiB` | 15.85 µs | **11.18 µs** | **1.42×** |
| `>= 128 KiB` (agent histories, `24 KiB` sample) | ~92.0 µs | **56.2 µs** warm / **57.7 µs** pressure | **~1.6×** (`1.52×` vs prior `PfBatch` `85.5 µs`) |

### `TLV3` v5 (`Mul32` + ARM64 Kernel) Paired A/B Latency (`o200k`, Apple Silicon)

Interleaved warm and 64 MiB cache-pressure medians comparing `TLV3` v5 against
`TLV3` v4 (`6ddcd2a`):

| Workload | `TLV3` v4 Warm / Pressure | **`TLV3` v5** Warm / Pressure | Notes |
| --- | ---: | ---: | --- |
| Short `<= 128 B` (`Selective`) | `0.07` / `0.23 µs` | **`0.07`** / **`0.17 µs`** | Parity / faster under pressure |
| Medium `193–512 B` (`Selective`) | `0.17` / `0.22 µs` | **`0.17`** / **`0.22 µs`** | Rebalanced `ShortTri32` (`Mul32`) |
| `32–128 KiB` (`Selective`) | `2.51` / `2.86 µs` *(8 KiB)* | **`4.95`** / **`5.18 µs`** *(16 KiB)* | `512 × 32 B` (`2×` sample): `-54%` to `-67%` fewer `>5%` errors |
| `>= 128 KiB` (`o200k Selective 24K`) | `9.24` / `9.66 µs` | **`8.36`** / **`8.59 µs`** | **~10–11% faster** via `Mul32` + branchless `csel` + SWAR run check |
| `>= 128 KiB` (`Universal Selective 24K`) | `9.25` / `9.43 µs` | **`8.33`** / **`8.53 µs`** | **~10% faster** |
| `>= 128 KiB` (`tokens_range`, 11 profiles) | `85.54` / `86.43 µs` | **`56.24`** / **`57.66 µs`** | **1.50×–1.52× faster** (`~5.1 µs/profile`, bit-exact) |

### Node.js / Edge WASM: Full vs Sub-1 MiB `tocolo-light/universal`

This earlier Node v22 run on Apple Silicon used a `224 B` English/CJK/JSON
payload in `Selective` mode. The sizes in this table belong to the timed
build. See the footprint table below for the current modules.

| npm Import | WASM Size (raw / gz9) | Cold `import` + 1st Count | Warm `tokens(224 B)` | `tokensBatch(1,000)` | `tokensRange(224 B)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tocolo-light` (all 26 + universal + v1 + media) | `7.09 MiB` / `4.51 MiB` | 47.0 ms | **0.36 µs** (`o200k`) / **0.25 µs** (`univ`) | **0.34 ms** (`o200k`) / **0.22 ms** (`univ`, 4.55M/s) | **2.65 µs** |
| `tocolo-light/universal` (edge universal-only) | **`314.4 KiB` / `194.0 KiB`** | **4.05 ms** (**11.6× faster**) | **0.25 µs** | **0.225 ms** (4.44M/s) | — |

### Python `cp310-abi3` Accelerator vs Portable `ctypes`

Building with `python3 scripts/package.py --abi3` compiles
[accelerator.c](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/bindings/python/accelerator.c) against the CPython 3.10+
Limited API (Apple Silicon arm64, Python 3.12):

| Python Operation | Portable `ctypes` | `cp310-abi3` C Accelerator | Speedup |
| --- | ---: | ---: | ---: |
| `est.tokens(224 B)` | 941 ns | **234 ns** | **4.0×** |
| `est.tokens_batch(1,000 × short)` | 392.5 ns/item (`2.16×` vs loop) | **86.1 ns/item** | **4.6×** |
| `est.tokens_batch(1,000 × 224 B)` | 0.91 ms | **0.13 ms** (7.7M/s) | **7.0×** |
| `tokens_range(224 B)` (11 profiles) | 2.44 µs | **1.74 µs** | **1.4×** |
| `stream.push(2 KiB)` | 1,234 ns | **609 ns** | **2.0×** |
| `stream.push(11 B)` | 801 ns | **170 ns** | **4.7×** |
| `frag.join(b).averaged_tokens()` | 759.3 ns | **181.6 ns** | **4.2×** |
| `chunks(256 KiB, max=512, overlap=64, word)` | — | **148.4 µs** | Single-pass C `overlap_start` (`7.05×` vs `raw[pos:]`) |
| `chat_tokens(50 messages)` | **32.6 µs** (`1.94×` batched) | **12.5 µs** | Role-cached + `dict` fast-path + `tokens_batch` (`6.3×`) |
| `fit_messages(50 messages, all / bud=500)` | **40.1 µs** / **21.9 µs** | **14.9 µs** / **6.0 µs** | Exponential `8→16→32` chunk-batch (`ctypes`); direct role cache (`abi3`) |

The two `stream.push` rows include per-stream synchronization. They come from
nine shuffled trials on an M5 Max with CPython 3.12.12, using a warmed
`gpt` stream and the strings `"hello world"` and `"word123 " * 256`. Each trial
took the median of three runs of 45,000 short or 25,000 long pushes. The table
reports medians across trials. Other rows are earlier measurements and can
vary across builds.

### Multi-Language `tokens_batch` Throughput (2,000 Short Prompts, Apple Silicon)

| Binding | Per-Item Loop | Optimized `tokens_batch` | Speedup | Strategy |
| --- | ---: | ---: | ---: | --- |
| **Swift** | 89 ns/item | **58 ns/item** | **1.53×** | Zero-copy `withUTF8` + zero-ARC `tokens` |
| **Browser Chrome Blink** (WASM, 1k ASCII) | 206 ns/item | **85–106 ns/item** | **1.94×–2.41×** | Joined-NUL single `TextEncoder.encodeInto` per short tile |
| **JVM (Java/Kotlin JNA)** | 2,690 ns/item | **301 ns/item** | **8.95×** | 256-item / 1 MiB single JNA `Memory` arena |
| **Ruby (Fiddle)** | 1,899 ns/item | **364 ns/item** | **5.22×** | 256-item zero-copy `Fiddle::Pointer` tile |
| **Go (cgo)** | 150 ns/item | **106 ns/item** | **1.42×** | Contiguous cgo-safe tile (`GOEXPERIMENT=cgocheck2` clean) |

### Batched 11-Profile `tokens_range_batch` (1,000 Prompts, Apple Silicon)

Profile-major micro-batching shares `WORD_QUADS` / `FOUR_TAGS` / `TRI_TAGS` probing across 16–32 items and sweeps each of the 11 frontier profiles sequentially in L1D/L2 (`Selective` mode, 100% bit-exact with per-item `tokens_range`):

| Binding | `short<=128B` Single → Batch | Speedup | `mixed/lines 1k` Single → Batch | Speedup |
| --- | ---: | ---: | ---: | ---: |
| **Rust** | `523 → 380 ns/item` (`35 ns/model`) | **1.38×** | `2,952 → 2,480 ns/item` | **1.19×** |
| **Swift (C ABI)** | `528 → 365 ns/item` (`33 ns/model`) | **1.44×** | `2,167 → 1,856 ns/item` | **1.17×** |
| **Go (cgo)** | `615 → 376 ns/item` (`34 ns/model`) | **1.64×** | `2,266 → 1,920 ns/item` | **1.18×** |
| **Node v22 (WASM)** | `909 → 537 ns/item` (`49 ns/model`) | **1.69×** | `3,237 → 2,641 ns/item` | **1.23×** |
| **Browser Chrome 159 (WASM)** | `952 → 641 ns/item` (`58 ns/model`) | **1.49×** | `3,233 → 3,300 ns/item` | **0.98×** |
| **Python `abi3`** | `903 → 642 ns/item` (`58 ns/model`) | **1.41×** | `2,580 → 2,163 ns/item` | **1.19×** |
| **JVM (Java/Kotlin JNA)** | `3,094 → 709 ns/item` (`64 ns/model`) | **4.37×** | `5,859 → 3,090 ns/item` | **1.90×** |
| **Ruby (Fiddle)** | `2,076 → 884 ns/item` (`80 ns/model`) | **2.35×** | `3,405 → 2,390 ns/item` | **1.42×** |
| **Python `ctypes`** | `2,016 → 987 ns/item` (`90 ns/model`) | **2.04×** | `3,270 → 2,501 ns/item` | **1.31×** |

### Zero-Copy `O(N)` RAG Chunking & Batched Chat Across Bindings (`256 KiB` Doc, `max=512`)

| Binding | `chunks` (`ov=0`) | `chunks` (`ov=64`, Word) | Notes |
| --- | ---: | ---: | --- |
| **Go (cgo)** | **103.3 µs** (`2.97×` faster) | **133.5 µs** (`3.36×` faster) | Single `utf8.ValidString` + C ABI `overlap_start` |
| **Swift (C ABI)** | **120.4 µs** (`3.20×` faster) | **137.6 µs** (`3.82×` faster) | Single `withUTF8` pointer arithmetic + `overlap_start` |
| **Python `abi3`** | **94.8 µs** (`6.05×` faster) | **148.4 µs** (`7.05×` faster) | Offset `prefix_v3` + C `overlap_start`; `chat_tokens(50)` **12.5 µs** (`6.3×`) |
| **Node v22 (WASM)** | **157.9 µs** (`7.42×` faster) | **247.4 µs** (`39.1×` faster) | Windowed WASM slices + in-WASM `overlap_start`; `truncate(56 KiB)` **1.5 µs**; `chatTokens(50)` **7.0 µs**; `fitMessages(50)` **12.1 µs** |
| **Ruby (Fiddle)** | **164.1 µs** (`3.02×` faster) | **~240 µs** (exact `overlap_start`) | Single UTF-8 check + `Fiddle::Pointer + pos`; `chat_tokens(50)` **32.1 µs** (`3.72×`) |
| **Browser Chrome 159 (WASM)** | **280.0 µs** | **~340 µs** (exact `overlap_start`) | Same windowed zero-copy WASM engine (`63.3 µs` on 56 KiB) |
| **JVM (Java/Kotlin JNA)** | **864.3 µs** (`4.20×` faster) | **~950 µs** (exact `overlap_start`) | Single JNA `Memory` buffer + `mem.share`; `chatTokens(50)` **36.0 µs** (`7.01×`) |
| **C++17** | — | Single-pass `overlap_start` | Stack role-cached + 256-slot tiled `chat_tokens(50)` **4.72 µs** (`1.15×`) |

## Distribution Footprints

| Artifact | Size | Notes |
| --- | ---: | --- |
| Rust standalone `.crate` | **3.6 MiB** | Compressed (`7.7 MiB` unpacked; `TLV3` v5 `Mul32` All-26 `Four64` + co-adapted `ShortTri32` + 4-way SWAR `Words128K` + pre-paged `TLR1` `src/runs.bin`) |
| Active long-text working set | **192 KiB** | L2-resident per profile (`Pair2 + Four64 + FOUR_TAGS`) |
| Short-text L2 working set (`Universal` / family) | **192 KiB** / **576 KiB** | `Universal` uses the unified `192 KiB` `Pair2 + Four64` core across every length; specific families use 4-way SWAR `Words128K` + `ShortTri32` |
| Full `v1 + v3` Browser/Node WASM | **7.10 MiB** (`4.52 MiB` gz9) | Requires runtime WASM compilation |
| Edge `tocolo-light/universal` WASM (`--no-default-features --features universal-only`) | **317.0 KiB** (**`195.2 KiB` gz9**) | 100% bit-exact with full `Profile::Universal`, `192 KiB` L2 |
| Slim `v1`-only WASM (`--no-default-features`) | **~348 KiB** | Includes `v1` + `media` |

## Reproducing Locally

```sh
cargo run --release --locked --offline --example speed
```

Historical `v1` and prototype benchmark logs (including TokenX, Node, Python,
and paired full-Tocolo comparisons) are preserved in:

- [research/tocolo.md](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/tocolo.md)
- [research/tokenx.md](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/tokenx.md)
- [research/rust-timings.tsv](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/rust-timings.tsv)
- [research/node-timings.json](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/node-timings.json)
- [research/python-timings.json](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/python-timings.json)
- [research/first-pass.md](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/first-pass.md)
- [research/agent-counting.md](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/agent-counting.md)
