# Time for an individual estimate

**Fast finished within about a microsecond at the 99th percentile
on the everyday workload.** For Balanced that figure was 2.71 µs.
On whole documents the corresponding numbers rose to 3.52 and 16.1 µs.
These are warm Rust calls with text ready to read. They exclude
bindings, formatting, network transit and service queues.

## Reading the percentiles

The median describes the middle call. The 95th and 99th percentiles
show the time taken by all but the slowest 5% and 1% respectively
within a family. The tables summarize four families. See the method
below. For the 13,169 everyday requests the units are nanoseconds.

| Everyday | Median ns | 95th ns | 99th ns |
| --- | ---: | ---: | ---: |
| Empty operation | 0 | 42 | 42 |
| Bytes ÷ 4 | 0 | 42 | 42 |
| Characters ÷ 4 | 41 | 167 | 292 |
| Direct | 63 | 542 | 855 |
| Fast | 84 | 708 | 1,000 |
| Balanced | 125 | 1,750 | 2,709 |
| Regular Tocolo | 1,584 | 31,188 | 49,959 |
| Sampled Tocolo | 1,604 | 31,625 | 50,480 |

A measured zero means the clock could not distinguish the two
readings. The empty operation and byte-length estimate have the same
percentiles. Use many calls together to compare such short operations.
The [throughput study](suffix.md) measured about 0.69 ns for bytes
divided by four under its batch conditions.

The everyday test contains 6,580 texts up to 128 bytes, 5,613 from
129 through 2,048 bytes, 913 from 2,049 through 8,192 and 63 larger
than that. Within the first two groups Fast's 95th percentiles were
125 and 708 ns respectively. In the third group Fast took 1,084 ns
at that percentile and Balanced took 3,250 ns.

For the 832 documents and 309 long Chinese contexts the units below
are microseconds. One microsecond equals 1,000 nanoseconds.

| Method | Documents median | 95th | 99th | Long Chinese median | 95th | 99th |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 1.35 | 3.08 | 4.33 | 1.40 | 2.85 | 4.19 |
| Fast | 1.60 | 2.90 | 3.52 | 1.44 | 2.88 | 3.94 |
| Balanced | 3.85 | 9.33 | 16.13 | 5.25 | 11.25 | 17.88 |
| Regular Tocolo | 146 | 1,376 | 2,202 | 645 | 1,493 | 1,626 |

Direct's median beat Fast on both longer tests. Its 99th percentile
was slower on both. The [Direct design](quad.md) does less work per
pair but can inspect a 4 KiB sample. Fast uses 2 KiB.

## Is the wider table faster on one request?

The [four-bit adjacent layout](suffix.md) beat Fast on everyday
batch time and CPU energy in all 19 families. The first single-call
comparison included three adjacent bits. After seeing the batch result,
we ran a [follow-up](../lab/adjacent_latency.py) to include four,
using the same Rust executable and a new shuffle. This pass covers
all 19 families on both the everyday and long Chinese tests and four
on the documents. The methods timed together also changed. Compare
values within the same pass.

| Everyday requests | Median ns | 95th ns | 99th ns |
| --- | ---: | ---: | ---: |
| Direct | 42 | 458 | 667 |
| Four bits, flat | 84 | 792 | 1,209 |
| Four bits, adjacent | 83 | 625 | 1,000 |
| Four bits, packed | 83 | 750 | 1,334 |
| Fast | 83 | 625 | 791 |
| Balanced | 125 | 1,542 | 2,458 |

The adjacent four-bit layout tied Fast at the median in all 19
families. At the 99th percentile it was slower in all 19. Its median
paired ratio was 1.26. On inputs of 129 to 2,048 bytes its 95th
percentile beat Fast, 500 ns versus 583 ns. On the 2,049 to 8,192
byte group that reversed, 1,125 ns versus 833 ns. The advantage in
batch cost can disappear when an application calls the estimator
once at a time.

In the same follow-up the adjacent layout's 99th percentile was
2.85 µs on documents and 2.58 µs on long Chinese contexts. Fast
needed 2.42 and 2.17 µs respectively. Prefer Fast when the slower
requests matter. [Follow-up aggregates](adjacent-latency.json).

## Selective and an optional exact retry

A [second worker](../lab/budget_bench.rs) measures the same four
families and adds Selective. It also checks the effect of calling
the exact counter when Selective returns a value within 10% of a
[test budget](budgets.md). All the values below are microseconds.

| Test | Selective median | 95th | 99th | With retries median | 95th | 99th |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complex, 128 tokens | 0.083 | 0.292 | 0.542 | 0.083 | 1.50 | 4.10 |
| Everyday, 512 tokens | 0.125 | 0.813 | 1.60 | 0.146 | 1.27 | 14.5 |
| Documents, 8,192 tokens | 2.13 | 4.90 | 7.73 | 2.96 | 193 | 1,080 |
| Long Chinese, 8,192 tokens | 2.77 | 5.52 | 7.98 | 3.96 | 864 | 1,036 |

A small fraction of exact calls has little impact on typical latency
on short texts but can dominate the slowest requests. This matters
for applications that need a predictable response time.
[Raw aggregates for this comparison](budgets.json).

## Why this uses a second clock

The [batch meter](energy.md) asks how much time and CPU energy it
takes to process a set of texts, then divides by the number of
texts. With short strings a processor can overlap work from nearby
calls. One clock reading per batch makes the cost of reading that
clock tiny. These measurements are useful for throughput.

The [single-call test](../lab/latency.rs) starts the clock with a
borrowed string ready and stops it as soon as it has the count.
The time includes dispatch and the measurement overhead. We also
time an operation that simply returns zero. It shows how precisely
we can distinguish small values. We do not subtract that cost.

Each process holds one tokenizer family. After one warm-up pass
per method, it runs five shuffled passes in a different method order.
All methods get the same permutation within a pass. Each new
process uses a different seed. Preparing the input order, converting
and loading data, checking results and sending them back to the
driver are outside the clock. No attempt is made to flush caches,
isolate cores or model server queueing. This is an in-memory test
on one Apple M5 Max.

## How to interpret the tails

Each percentile pools the five passes in each of three processes
for one family, using the higher adjacent observation. We report
the median of those percentiles across o200k, Gemma 4, Llama 4 and
Qwen 4. A 95th percentile describes the slower end of this workload,
including variation in the inputs themselves. A small minority of
individual calls can take much longer. The raw observations can
also reflect scheduling delays and clock resolution.

The [first driver](../lab/latency.py) uses the [same frozen executable](suffix.md)
as the throughput measurements. It checks each returned count in
the original text order against the corresponding measured batch,
including the warm-up pass. The aggregate also separates inputs
into byte ranges with at least 100 texts. Use the batch reports for
energy. Per-call timing includes enough instrumentation to distort
energy costs on a path this short.

[Aggregate results](latency.json) · [Reproduction](../lab/POLICY.md#single-call-latency)
