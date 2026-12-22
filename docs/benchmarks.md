# CPU Time & Throughput Benchmarks

All unified engine (`tocolo-light-v3`) timings below were measured with
balanced fresh-process interleaved runs on Apple Silicon (arm64 macOS) against
pinned `tocolo v2.1.0` (`exact_text`, single-threaded, `o200k` representative).
Three cache states are reported because table footprint matters in production:

- **First-pass**: newly constructed counter reading previously uncounted strings
  (includes warming lookup tables).
- **Cold (`+32 MiB`)**: cache evicted with a 32 MiB sweep before each pass.
- **Warm**: repeated passes over resident tables.

## Unified Engine (`tocolo-light-v3`, Default)

| Workload / Operation | First-Pass | Cold (+32 MiB) | Warm | Speedup vs Exact |
| --- | ---: | ---: | ---: | ---: |
| `policy19/everyday` (`13,169` texts, `Selective`) | **284 ns** | **269 ns** | **258 ns** | **19.4× – 21.1×** |
| `policy19/everyday` (`Fast` mode) | **180 ns** | **175 ns** | **166 ns** | **30.7× – 32.9×** |
| `policy19/everyday` (`Universal` no-arg) | **283 ns** | **268 ns** | **255 ns** | **~20×** |
| `short128` (`31,194` short texts `<= 128 B`) | — | **116.9 ns** | **115.1 ns** | — |
| `policy19/longform` (`309` docs, `Selective`) | **2.69 µs** | **2.61 µs** | **2.36 µs** | **286× – 337×** |
| `policy19/longform` (`Balanced` mode) | **3.74 µs** | **3.63 µs** | **3.31 µs** | **206× – 232×** |
| Agent `coding/rec` (`Selective`) | **3.58 µs** | **3.41 µs** | **3.03 µs** | **65× – 72×** |
| Agent `search/rec` (`Selective`) | **10.67 µs** | **10.22 µs** | **9.50 µs** | **157× – 203×** |
| Agent `code/plain` (`Selective`) | **4.97 µs** | **4.78 µs** | **4.65 µs** | **75× – 80×** |

### Asymmetric O(1) & Budget Primitives (Rust)

| Operation | Warm Latency | Notes |
| --- | ---: | --- |
| `Stream::resume` (53 KiB prefix) | **1.7 ns** | O(1) — reads only final 3 bytes |
| `Stream::push` (2 KiB agent turn) | **555 ns** | Bit-exact with `Mode::Full`, 40 B state |
| `Fragment::join` (3-way composition) | **25.0 ns** | O(1) associative 64 B monoid |
| `Fragment::averaged_tokens` | **26.8 ns** | Parity-invariant count |
| `Fragment::splice` (53 KiB prompt edit) | **64.1 ns** | Swap middle section in O(1) |
| `Estimator::truncate` (53 KiB -> 512 tokens) | **1.09 µs** | Single-pass O(budget) UTF-8 safe |
| `media::Profile::count` (image/audio/video) | **5–10 ns** | Pure integer metadata math |

### Single-Pass 11-Profile `tokens_range` (Rust / C ABI, `Selective`)

`tokens_range` computes `(low, median, high)` across `Universal` plus 10
frontier tokenizers (`o200k`, `claude-modern`, `gemma4`, `gemini4`, `llama4`,
`qwen4`, `deepseek`, `mistral`, `grok`, `mistral-large`) using an L2-friendly
hit-list batch (`PfBatch`) that hashes and probes shared `FOUR_TAGS` /
`TRI_TAGS` / `WORD_TAGS` once and sweeps each lane sequentially — 100%
bit-exact with calling all 11 estimators individually:

| Payload Size | 11× Individual Calls | Single-Pass `tokens_range` | Speedup |
| --- | ---: | ---: | ---: |
| `64 B` | 599 ns | **235 ns** | **2.55×** |
| `224 B` | 1,592 ns | **1,484 ns** | **1.07×** |
| `4 KiB` | 12.33 µs | **11.20 µs** | **1.10×** |
| `20 KiB` | 15.85 µs | **11.18 µs** | **1.42×** |
| `200 KiB` | 91.66 µs | **68.81 µs** | **1.33×** |

### Node.js / Edge WASM: Full vs Sub-1 MiB `tocolo-light/universal`

Measured on Node v22 (Apple Silicon arm64) on a `224 B` mixed English/CJK/JSON
payload (`Selective` mode):

| npm Import | WASM Size (raw / gz9) | Cold `import` + 1st Count | Warm `tokens(224 B)` | `tokensBatch(1,000)` | `tokensRange(224 B)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `tocolo-light` (all 26 + universal + v1 + media) | `7.11 MiB` / `4.48 MiB` | 42.5 ms | **0.21–0.49 µs** | **0.23 ms** (4.3M/s) | **2.65 µs** |
| `tocolo-light/universal` (edge universal-only) | **`656.9 KiB` / `495.5 KiB`** | **5.4–8.9 ms** (**~5×–7× faster**) | **0.27–0.48 µs** | **0.17 ms** (5.9M/s) | — |

### Python `cp310-abi3` Accelerator vs Portable `ctypes`

Building with `python3 scripts/package.py --abi3` compiles
[accelerator.c](../bindings/python/accelerator.c) against the CPython 3.10+
Limited API (Apple Silicon arm64, Python 3.12):

| Python Operation | Portable `ctypes` | `cp310-abi3` C Accelerator | Speedup |
| --- | ---: | ---: | ---: |
| `est.tokens(224 B)` | 941 ns | **234 ns** | **4.0×** |
| `est.tokens_batch(1,000 × 224 B)` | 0.91 ms | **0.13 ms** (7.7M/s) | **7.0×** |
| `tokens_range(224 B)` (11 profiles) | 2.44 µs | **1.74 µs** | **1.4×** |
| `stream.push(2 KiB)` | 1,269 ns | **633 ns** | **2.0×** |
| `stream.push(short)` | 876.5 ns | **70.5 ns** | **12.4×** |
| `frag.join(b).averaged_tokens()` | 759.3 ns | **181.6 ns** | **4.2×** |
| `chunks(20 KiB, max=256, overlap=32, word)` | 326.0 µs | **128.5 µs** | **2.5×** |

### Multi-Language `tokens_batch` Throughput (2,000 Short Prompts, Apple Silicon)

| Binding | Per-Item Loop | Optimized `tokens_batch` | Speedup | Strategy |
| --- | ---: | ---: | ---: | --- |
| **Swift** | 89 ns/item | **58 ns/item** | **1.53×** | Zero-copy `withUTF8` + zero-ARC `tokens` |
| **Browser Chrome Blink** (WASM, 1k ASCII) | 206 ns/item | **85–106 ns/item** | **1.94×–2.41×** | Joined-NUL single `TextEncoder.encodeInto` per short tile |
| **JVM (Java/Kotlin JNA)** | 2,690 ns/item | **301 ns/item** | **8.95×** | 256-item / 1 MiB single JNA `Memory` arena |
| **Ruby (Fiddle)** | 1,899 ns/item | **364 ns/item** | **5.22×** | 256-item zero-copy `Fiddle::Pointer` tile |
| **Go (cgo)** | 150 ns/item | **106 ns/item** | **1.42×** | Contiguous cgo-safe tile (`GOEXPERIMENT=cgocheck2` clean) |

### Batched 11-Profile `tokens_range_batch` (1,000 Prompts, Apple Silicon)

Amortizes FFI/WASM boundary crossings and schedules tiles by length tier (`Selective` mode, 100% bit-exact with per-item `tokens_range`):

| Binding | `short<=128B` Single → Batch | Speedup | `mixed_1k` Single → Batch | Speedup |
| --- | ---: | ---: | ---: | ---: |
| **Rust** | `903 → 876 ns/item` | **1.03×** | `2,296 → 2,258 ns/item` | **1.02×** |
| **Go (cgo)** | `722 → 679 ns/item` | **1.06×** | `2,315 → 2,249 ns/item` | **1.03×** |
| **Python `abi3`** | `1,237 → 1,042 ns/item` | **1.19×** | `2,581 → 2,406 ns/item` | **1.07×** |
| **Python `ctypes`** | `1,900 → 1,280 ns/item` | **1.48×** | `3,281 → 2,763 ns/item` | **1.19×** |
| **Node v22 (WASM)** | `1,293 → 1,163 ns/item` | **1.11×** | `3,662 → 3,431 ns/item` | **1.07×** |
| **Browser Chrome 159 (WASM)** | `1,400 → 1,200 ns/item` | **1.17×** | `3,500 → 3,300 ns/item` | **1.06×** |

## Distribution Footprints

| Artifact | Size | Notes |
| --- | ---: | --- |
| Rust standalone `.crate` | **3.4 MiB** | Compressed (`7.5 MiB` unpacked; `TLV3` v4 4-way SWAR `Res16K+Err` + `Four64 Res32K+Shrink(100)` + `ShortTri32 Shrink(200)` + pre-paged `TLR1` `src/runs.bin`) |
| Active long-text working set | **192 KiB** | L2-resident per profile (`Pair2 + Four64 + FOUR_TAGS`) |
| Short-text L2 working set (`Universal` / family) | **512 KiB** / **576 KiB** | Single-`u64` inline 4-way SWAR `WORD_QUADS` (`256 KiB` shared, `-192 KiB` on `Universal`) |
| Full `v1 + v3` Browser/Node WASM | **7.11 MiB** (`4.48 MiB` gz9) | Under V8's 8 MiB main-thread sync-compile cap |
| Edge `tocolo-light/universal` WASM (`--features universal-only`) | **656.9 KiB** (`495.5 KiB` gz9) | Under 500 KiB compressed — 100% bit-exact with full `Profile::Universal`, fits Cloudflare Workers Free Tier's `1 MiB` cap with >50% headroom |
| Ultra-slim edge WASM (`--features universal-slim`) | **462.1 KiB** (`320.3 KiB` gz9) | `320 KiB` L2 (`64K` rank-folded `WORD_QUADS`, no `ShortTri32`, 0 B `.crate` cost); `20–40%` faster on short/medium prompts |
| Slim `v1`-only WASM (`--no-default-features`) | **~348 KiB** | Includes `v1` + `media` |

## Reproducing Locally

```sh
cargo run --release --locked --offline --example speed
```

Historical `v1` and prototype benchmark logs (including TokenX, Node, Python,
and paired full-Tocolo comparisons) are preserved in:

- [research/tocolo.md](research/tocolo.md)
- [research/tokenx.md](research/tokenx.md)
- [research/rust-timings.tsv](research/rust-timings.tsv)
- [research/node-timings.json](research/node-timings.json)
- [research/python-timings.json](research/python-timings.json)
- [research/first-pass.md](research/first-pass.md)
- [research/agent-counting.md](research/agent-counting.md)
