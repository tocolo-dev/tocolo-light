# One Rust core or a port in each language?

**Keep Light independent and keep Rust as the one implementation of
the scoring rules.** Reuse the adapters where the input can cross
cheaply. JavaScript needs a separate decision about how to get its text
to the scorer. A future opt-in dependency from Tocolo could offer a quick
estimate before exact counting near a limit. Keep that decision separate
from choosing a scoring method.

These measurements use a private V2 build. The existing [V1 packages
and ABI](bindings.md) are unchanged. We compare the same Fast result
for every implementation on the o200k route for GPT-5.5.

## Why dividing by four can seem accurate

| Input | Bytes ÷ 4 | Characters ÷ 4 | V2 Fast | V2 Balanced |
| --- | ---: | ---: | ---: | ---: |
| English dialogue | 6.92% | 6.92% | 1.92% | 4.17% |
| Math questions and solutions | 20.82% | 20.85% | 5.01% | 5.57% |
| Rust source | 27.52% | 27.52% | 3.03% | 2.70% |
| Multilingual Q&A | 31.56% | 25.05% | 6.03% | 5.42% |
| **All 13,712** | **27.14%** | **23.89%** | **4.73%** | **4.57%** |

The cells give total absolute error divided by total reference tokens.
The combined byte estimate was only 2.47% high. It underestimated Rust
by 22.24% and overestimated multilingual Q&A by 22.43%. Summing first
would conceal those misses. Here “characters” counts Unicode scalars.
Python `len(str)` can read that length directly. JavaScript `string.length`
counts UTF-16 units. Neither is the UTF-8 byte count of an arbitrary
string. All three length rules round up in these tests.

## Costs at the call boundary

Every row below returns the same Fast counts. The mixed columns cover
the 13,712 texts above. Long inputs are 40 mixed contexts around 128,000
o200k tokens each, averaging 601,319 UTF-8 bytes. Lower is better.

| Input and implementation | Mixed ns | Mixed CPU µJ | Long µs | Long CPU µJ |
| --- | ---: | ---: | ---: | ---: |
| Rust borrowed `&str` | 72 | 0.53 | 0.54 | 4.01 |
| Python native accelerator, warm `str` | 115 | 0.84 | 0.61 | 4.46 |
| Python native accelerator, checked `bytes` | 272 | 1.67 | 169.82 | 889 |
| Python decode bytes and count new `str` | 498 | 3.16 | 517.45 | 3,219 |
| Python `ctypes`, warm `str` | 839 | 6.47 | 1.35 | 10.58 |
| Pure Python, prevalidated bytes | 25,379 | 203 | 136.28 | 1,117 |
| Node, string through Wasm adapter | 422 | 2.76 | 399.04 | 2,558 |
| Node, checked bytes through Wasm adapter | 450 | 2.82 | 235.68 | 1,387 |
| Node, prevalidated bytes already in Wasm | 162 | 1.14 | 1.10 | 7.90 |
| JavaScript port, prevalidated bytes | 328 | 2.45 | 1.87 | 13.79 |
| JavaScript port, string | 560 | 3.77 | 396.79 | 2,543 |

- The native Python accelerator reuses the UTF-8 representation of a
  warm string. The first conversion can be expensive. Decoding and
  taking the length alone cost 246.6 ns on mixed and 211.6 µs on long
  inputs. Dividing the length of an existing string by four took 28.8 ns
  on mixed inputs. The Python loop and dispatch contribute to each time.
- The Wasm string adapter validates, encodes into linear memory, counts
  and clears the scratch bytes. Checking and encoding the long strings
  into a scratch buffer alone took 384.7 µs. A pure JS port pays much of
  the same cost. The resident control measures already staged immutable
  UTF-8 in a separate instance. It excludes the initial copy and any
  allocation. Reuse only makes sense if callers can maintain that invariant.
- Checked byte entry points still validate the entire input. The two
  single-family ports omit arbitrary byte validation and model lookup.
  They are lab controls. Do not expose an unchecked buffer API to general
  callers. A sampled UTF-16 estimator would require its own accuracy tests.

CPython 3.13.1 and Node 22.17.0 used one resolved estimator on an Apple
M5 Max. Measurements report medians from three processes with five
trials per process and the same [CPU accounting](energy.md). The
Rust rows come from the earlier [panel](panel.md). These are warm
throughput costs per call. Cold startup and retaining text in memory
are outside the timer. [Aggregate measurements and checks](adapters.json)
include validation against every corresponding Rust result.

## Package sizes

The checkout and the download tell different stories. At `d2594de` Light
tracked 224 files totaling 18.10 MB. The pinned Tocolo tree tracked 591
files totaling 12.26 MB. Most of the Light bytes came from scoring tables.
The following are actual local files on macOS arm64. MiB means 1,048,576
bytes. The Rust archive includes V2. The Light Python and Node archives
still carry V1.

| Artifact | Compressed MiB | Unpacked MiB |
| --- | ---: | ---: |
| Light V1 accelerated Python wheel | 0.48 | 3.50 |
| Tocolo 2.1.0 accelerated Python wheel | 5.92 | 14.16 |
| Light V1 Node and browser package | 0.77 | 7.26 |
| Tocolo 2.1.0 native Node platform package | 5.95 | 13.89 |
| Light Rust crate with V2 | 7.25 | 15.80 |
| Light CLI and native library archive | 8.13 | 22.37 |

The JS and Node artifacts target different runtimes and package layouts.
The private V2 library alone is 16.54 MiB. Its Wasm binary is 16.12 MiB.
The Python payload compresses to about 7.34 MiB using zlib level 6.
Only the V1 wheel is an order of magnitude smaller than the corresponding
Tocolo wheel. [Size inventory](footprint.json) includes actual file sizes
and separate compression estimates.

## Switching families

A small download matters little if it slows the common case. Active table
size does matter when requests rotate through all 19 exact families. This
is the earlier 26,144-text validation set, with one tokenizer assigned to
each text. Grouping changes only order. Method variants in this table
use their original calibration, before the [wider fits](languages.md).

| Layout | Scoring tables, 26 families | Grouped ns | Rotating ns | Rotating CPU µJ | Rotating error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pairs | 1.63 MiB | 80 | 87 | 0.68 | 3.58% |
| Three-byte stride | 416 MiB | 72 | 101 | 0.65 | 3.54% |
| Direct | 416 MiB | 90 | 132 | 0.85 | 2.87% |
| Pooled | 2.63 MiB | 123 | 139 | 1.08 | 2.79% |
| Compact | 8.13 MiB | 121 | 155 | 1.17 | 2.69% |
| Corrected | 442 MiB | 176 | 287 | 1.66 | 2.38% |

[Five process runs](compact-order.json) check every prediction in both
orders. The table sizes cover scoring weights only, before repeated-run
handling, code and metadata. Pooled uses a 64 KiB pair table per family
and a common 1 MiB correction. It is an attractive multi-family candidate.
For services that pin a single tokenizer, the full Direct and Corrected
tables cost 16 and 17 MiB respectively.

## Distribution decision

Keep the existing methods available internally. Before a public release,
freeze shared count fixtures, select at most two defaults from the measured
tradeoffs and keep an explicit estimate marker on every result with
metadata. Test the primary Python accelerator and JS string paths on real
packages before adding more native ports. Consider optional family packs
if large tables continue to win. The [reproduction steps](../lab/README.md#distribution-experiments)
build the prototypes without modifying the shipping adapters.
