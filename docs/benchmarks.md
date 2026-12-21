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

### Python `abi3` Accelerator vs Portable `ctypes`

Building with `python3 scripts/package.py --abi3` compiles
[accelerator.c](../bindings/python/accelerator.c) against the CPython 3.10+
Limited API:

| Python Operation | Portable `ctypes` | `cp310-abi3` C Accelerator | Speedup |
| --- | ---: | ---: | ---: |
| `stream.push(chunk)` | 876.5 ns | **70.5 ns** | **12.4×** |
| `frag.join(b).averaged_tokens()` | 759.3 ns | **181.6 ns** | **4.2×** |

## Distribution Footprints

| Artifact | Size | Notes |
| --- | ---: | --- |
| Rust standalone `.crate` | **~3.8 MiB** | Compressed; all 26 + `Universal` + `v1` + `chat` + `media` |
| Active long-text working set | **192 KiB** | L2-resident per profile (`Pair2 + Four64 + FOUR_TAGS`) |
| Full `v1 + v3` Browser/Node WASM | **7.21 MiB** | Under V8's 8 MiB main-thread sync-compile cap |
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
