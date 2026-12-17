# What two extra bytes buy us

Balanced in the [Rust preview](preview.md) adds a four MiB table to
the same parameters as Fast. On the 44,911 requests we used to choose
the architecture, the longer context reduced weighted error from 3.70%
to 2.83% at the same sampling budget. The cost rose from 61 to 116 ns
per request. We tested the final choices [on new sources](transfer.md)
after freezing them.

## One correction per pair

Take the middle pair in `abcdef`. We want the number of tokens beginning
at `c` or `d`. A three-byte lookup sees `bcd`. A second lookup sees
`bcde`. That alone is [Corrected](commands.md). Seeing both `a` and
`f` can change the answer again, especially for multi-byte letters,
common endings, spacing and short words. The new correction sees all
six bytes. It needs no branching on language and no segmentation into
words. The scan steps by two bytes.

A dense six-byte table would take 256 TiB for one byte per entry.
We use the high 21 bits of a multiplicative hash for the address. The
next eight bits act as a fingerprint. In each slot the most frequent
training context seen at least twice supplies the fingerprint. On a
mismatch the adjustment is zero. Collisions can still pass this check.
We include those collisions when fitting. The adjustment is a signed
integer in units of 1/64 token. We round once after summing.

The [training code](../lab/six_fit.py) uses the same 785,258 calibration
texts as the [short-command study](commands.md). Both alignments supply
81,740,741 points, of which 57,773,418 pass the fingerprint check.
No evaluation row enters the regression. These seven panels have
already guided experiments, so **all 490,498 rows are validation**.
A row can be related to another row, such as translations of a sentence.

## Architecture choices

| Method | Scoring tables per family | What changes |
| --- | ---: | --- |
| Direct | 16 MiB | Three-byte lookup |
| Corrected | 17 MiB | Add a four-byte correction |
| Plain | 18 MiB | Direct plus a six-byte correction with no fingerprint |
| Tag | 20 MiB | Direct plus the fingerprinted correction |
| Deep | 21 MiB | Fit all three lookups jointly |
| Delta | 21 MiB | Keep the quantized Corrected tables and fit only the new residual |
| Trio | 20 MiB | Score three central bytes per step with a fingerprinted correction |

Table sizes exclude model routing, repeated-run rules and code.
Deep would need 38 MiB alongside Corrected. Delta needs 21 MiB for
both modes together. The runtime shape and speed of Deep and Delta
are almost identical.

The table below gives the mean of the 19 families' weighted absolute
percentage errors. Each family divides total absolute misses by total
reference tokens. Lower is better. Pair methods here use 4, 8 or 16 KiB
of interior payload by input size. Trio uses 3, 6 or 12 KiB.

| Panel | Rows | Corrected | Trio | Plain | Tag | Deep | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Commands and formatting](commands.md) | 24,275 | 3.51% | 3.73% | 3.09% | 2.84% | 2.58% | 2.79% |
| [Requests](pieces.md) | 44,911 | 3.70% | 4.03% | 3.31% | 3.07% | 2.81% | 2.83% |
| [Applications](four.md) | 30,261 | 3.61% | 3.81% | 3.13% | 2.94% | 2.67% | 2.79% |
| [Mixed](panel.md) | 13,712 | 2.56% | 2.65% | 2.55% | 2.33% | 2.11% | 2.22% |
| [FLORES](languages.md) | 167,641 | 3.09% | 4.11% | 2.98% | 2.95% | 2.65% | 2.75% |
| [WiLI](world.md) | 109,428 | 1.88% | 2.24% | 1.71% | 1.63% | 1.49% | 1.57% |
| Development | 100,270 | 2.82% | 3.18% | 2.68% | 2.49% | 2.40% | 2.48% |

Delta's largest family error across those panels was 4.66% on FLORES.
The independent counts cover raw text. A family's average says little
about an individual message.

## Where the extra work helps

These timings cover four representative families (o200k, Gemma 4,
Llama 4 and Qwen 4) on the Apple M5 Max. Entries are medians of warm
single-threaded measurements. CPU energy in joules per million calls
is numerically the same as microjoules per call. See the
[measurement protocol](energy.md) for the host and counters.

| Method | Command ns | Request ns | Request J per million | Request speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Direct | 18.9 | 38.2 | 0.29 | 46.5× |
| Corrected | 26.1 | 61.5 | 0.47 | 29.0× |
| Trio | 26.2 | 62.3 | 0.47 | 28.7× |
| Plain | 29.0 | 73.2 | 0.56 | 24.2× |
| Tag | 35.1 | 86.9 | 0.66 | 20.5× |
| Deep | 43.5 | 116.7 | 0.90 | 15.3× |
| Delta | 43.5 | 116.4 | 0.89 | 15.3× |
| Delta, both alignments | 75.0 | 210.1 | 1.63 | 8.5× |
| Deep, dictionary through 48 bytes | 86.0 | 153.5 | 1.07 | 11.6× |
| Tocolo sampled | 1,070 | 1,804 | 11.46 | 0.99× |
| Tocolo regular | 1,057 | 1,785 | 11.24 | 1.0× |

* Trio cost about the same as Corrected and lost accuracy on all seven
  panels. The older [three-byte stride](stride.md) remains useful where
  lookup cost matters most.
* Scanning both alignments on inputs through 4 KiB improved Delta on
  requests from 2.83% to 2.65%. It missed the 10× speed goal there.
  Switching to [learned pieces](pieces.md) through 48 bytes improved
  Deep on commands from 2.58% to 2.04%. The slowest family fell to 7.5×
  regular on commands and this required a separate dictionary.
* On forty previous contexts around 128k tokens, Delta took 11.75 µs
  with 1.30% error, Corrected 6.22 µs with 1.75%, and Tocolo sampled
  435 µs with 0.78%. These errors average the four timed families.
  Regular took 696 µs. For an exact budget check its extra cost buys
  certainty on these supported tokenizers.

The preview keeps the two modes with shared tables. Fast uses the
smaller 2 KiB budget and 32-byte windows. Balanced uses Delta with
64-byte windows. The other methods remain in the lab.

[Aggregate results](six.json) · [Reproduce](../lab/README.md#six-byte-contexts) ·
[Run the preview](preview.md)
