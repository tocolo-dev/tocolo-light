# One lookup with two neighboring bytes

**Keeping the preceding byte intact worked best.** Adding two low
bits of the following byte reduced weighted error on six of nine
validation sets. On the 42,343 programming, SQL and translation inputs
it recovered about 71% of the error reduction from Direct to Fast
at about 39% of the additional time. Throwing away two or three
preceding bits to keep a 16 MiB table was usually a loss.

| Counter on those inputs | Weighted error | ns per call | CPU J per million | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Direct | 3.58% | 37.6 | 0.283 | 31.4× |
| Low 22 | 3.77% | 42.0 | 0.319 | 28.1× |
| Low 33 | 3.78% | 42.8 | 0.326 | 27.6× |
| High 22 | 4.00% | 39.3 | 0.305 | 30.0× |
| Low 02 | 3.17% | 46.6 | 0.343 | 25.2× |
| High 02 | 3.40% | 48.2 | 0.337 | 24.3× |
| Fast | 3.00% | 60.8 | 0.452 | 19.5× |
| Balanced | 2.60% | 115.3 | 0.814 | 10.2× |
| Regular Tocolo | 0% | 1,181 | 7.121 | 1× |

**The extra bits cost more than the instruction count suggests.**
Direct and Low 02 retired roughly 902 and 912 instructions per call.
The estimated cycle counts were 164 and 204. Table size quadrupled.
This is consistent with extra memory latency, though the meter
cannot isolate cache misses. The [next experiment](suffix.md)
changes the location of scores while preserving their values.

| Other validation inputs | Direct | Low 02 | Fast | Balanced |
| --- | ---: | ---: | ---: | ---: |
| Math, API fragments and emoji | 3.07% | 3.27% | 2.96% | 2.71% |
| SQL and science | 4.93% | 4.42% | 3.88% | 3.33% |
| Technical | 3.85% | 3.66% | 3.48% | 2.61% |
| Mixed | 4.07% | 3.64% | 3.31% | 2.32% |
| Commands and formatting | 6.70% | 5.98% | 5.06% | 4.12% |
| Structured | 1.44% | 1.53% | 1.83% | 1.51% |
| Number runs | 0.05% | 0.08% | 0.04% | 0.06% |
| Intact documents | 3.66% | 3.57% | 4.00% | 2.57% |

The more expensive layout had little appeal on the earlier complex
test, where Direct was more accurate and faster. On intact documents
Low 02 needed 1,005 ns, slower than both Direct at 768 ns and Fast
at 851 ns. Fast uses a smaller sampling budget. This is an indication
to evaluate by input type before recommending a single layout.

## How one address can exploit two neighbors

Write the four adjacent bytes as `a b c d`. The prediction concerns
the middle pair `b c`. The counting loop already reads four bytes
at once. Direct uses 24 of the 32 bits to fetch a single integer
score for `a b c`. We can change which bits form the address while
keeping the same number of reads.

| Variant | Preceding byte `a` | Following byte `d` | Table per family |
| --- | --- | --- | ---: |
| Direct | All | None | 16 MiB |
| Low 22 | Top 6 bits | Low 2 bits | 16 MiB |
| Low 33 | Top 5 bits | Low 3 bits | 16 MiB |
| High 22 | Top 6 bits | High 2 bits | 16 MiB |
| Low 02 | All | Low 2 bits | 64 MiB |
| High 02 | All | High 2 bits | 64 MiB |

All 16 bits of the central pair remain available. Taking low bits of
`d` allows the [Rust code](../lab/projection.rs) to mask a contiguous
range of the word in little-endian order. High bits can distinguish
broad classes such as a following ASCII letter, space or UTF-8
continuation. High 02 uses a rotate and mask. Forecasting which
tradeoff works best is hard because changing the address also changes
which scores fit near one another in cache.

## Learning and controls

The [fitter](../lab/projection_fit.py) starts from the recalibrated
[Direct table](quad.md). When prefixes collapse into the same address,
it averages their scores using training frequencies. Unobserved
prefixes use the unweighted mean. An adjustment for each observed
address starts with the residual at known token boundaries, then a
regularized fit reduces the error on total token counts for both
alignments. We combine and round the scores offline. Inference reads a
single byte and adds it to the sum. The new layouts keep Direct's
4 KiB sample budget, run shortcuts and treatment of endpoints.

These are validation experiments for four families, o200k, Gemma 4,
Llama 4 and Qwen 4. Every family uses the same held-constant inputs
and Direct parameters as the earlier comparison. The [audit](../lab/projection_report.py)
reconstructs 636,852 integer counts per layout using the Python training code on
ordinary inputs up to 4 KiB. It excludes repeated-character and
all-digit shortcuts. The Rust tests check every combination of the
two outer bytes for five central pairs. Fast, Balanced and Direct
must match previous saved counts on all inputs.

Timings use one resolved counter and a borrowed Rust string on an
Apple M5 Max. Each family gets three processes with five rotations
per process. The [CPU energy estimate](energy.md) includes all
threads in the process. Time, energy and paired ratios are separate
medians. Error is the mean of within-family weighted absolute
percentage errors.

[Aggregate results](projection.json) · [Reproduction](../lab/POLICY.md#one-read-per-two-bytes)
