# Can a 48-byte model improve a short sample?

## What did the wider scan buy?

For a 512-byte sample of an intact document, the correction trained
on differences cut weighted error from **5.92% to 4.75%**. With
the same computation and prices trained on individual blocks, the
result was 5.23%. The training objective mattered. On the reading
workload the individual block prices made the estimate worse in
17 of 19 families. The paired prices improved 18 of 19.

Each cell is the average of the per-family weighted absolute errors
across 19 tokenizers. The first four columns all use the same 512
detailed bytes. The last two use 1,024. The adjustment always
uses a wide sample of up to 4,096 bytes in this table. Short
inputs retain the same answer.

| Validation text | Plain 512 | Block | Paired | One table | Plain 1,024 | Paired 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Everyday | 4.19% | 3.80% | 3.40% | 3.69% | 3.21% | 2.79% |
| Technical | 5.74% | 4.67% | 4.48% | 4.87% | 4.25% | 3.87% |
| Mixed | 4.51% | 3.98% | 3.69% | 3.98% | 3.56% | 3.13% |
| Intact documents | 5.92% | 5.23% | 4.75% | 5.28% | 4.62% | 4.17% |
| Long Chinese | 5.46% | 5.26% | 4.75% | 4.69% | 4.59% | 4.15% |
| Japanese and Chinese reading | 5.47% | 5.89% | 5.15% | 5.20% | 4.94% | 4.78% |

For 832 documents and 19 tokenizers, 9,828 estimates improved with
the paired 512-byte correction and 5,924 got worse. The fraction
within 5% went up from 49.4% to 59.6%. Only 13 families got below
5% weighted error, with a worst result of 5.78%. The largest
undercount was still 6,630 tokens. Expanding the detailed sample
to 1,024 bytes without any correction also improved average error
over the paired 512-byte estimate. Time and energy matter when
choosing how to spend those extra lookups.

A cheap wide scan by itself did poorly. Keeping Fast's endpoint and
run rules but replacing all sampled interiors with the 2,048-byte
coarse scan gave 27.56% error on the documents. Ordinary Fast
was at 3.86% and Balanced at 2.52%.

## Is the extra work worth it?

**For a fixed calculation, SIMD helped.** On the documents
the vector implementation was 4.77× as fast as scalar Rust and used
26% of the CPU energy for the same answer. All 3,431,153 estimates
in this comparison, including short inputs, agreed exactly.

For a fixed time budget there is another option. A plain 1,024-byte
sample had slightly **lower** error than the paired 512-byte estimate
on all 19 families taken together. The table below shows the four
families with timings, where the two changed places. On these four,
the paired 512-byte scan with the wider view used 93% of the time
and 111% of the CPU energy of the plain 1,024-byte pass. Against
ordinary Fast, it used 55% of the time and 62% of the CPU energy.
Fast met the accuracy target on all 19 families here. Keep the SIMD
calculation as a research option.

| 832 documents | ns per call | CPU J per million | Error on timed families |
| --- | ---: | ---: | ---: |
| Plain 512 | 253 | 1.71 | 6.10% |
| Scalar 512 and 2 KiB, block prices | 1,691 | 10.42 | 5.51% |
| SIMD 512 and 2 KiB, block prices | 358 | 2.68 | 5.51% |
| Paired 512 and 2 KiB | 356 | 2.63 | 5.12% |
| One table, 512 and 4 KiB | 417 | 3.06 | 5.34% |
| **Paired 512 and 4 KiB** | **480** | **3.73** | **4.75%** |
| Plain 1,024 | 538 | 3.35 | 4.83% |
| Paired 1,024 and 4 KiB | 682 | 5.11 | 4.32% |
| Direct | 816 | 5.82 | 3.66% |
| Fast | 874 | 5.97 | 4.00% |
| Balanced | 3,836 | 25.41 | 2.57% |
| Regular Tocolo | 388,715 | 2,508 | 0% |

The paired 512-byte scan with a 4 KiB view had 4.29% error for
o200k, 4.25% for Gemma 4, 4.73% for Llama 4 and 5.73% for Qwen 4.
On everyday requests it took 112 ns and 0.90 CPU joules per million,
at 3.43% error among these four. Direct was cheaper and more accurate
there at 91 ns, 0.73 joules and 3.34%. The paired comparison across
all 19 families looks different from choosing the best average of
a few measured ones.

Each time and energy is the median across those four families on one
Apple M5 Max. For ratios we divide within a family first and then
take the median. We used the [process energy method](energy.md)
with three fresh processes and five rounds per operation. The
measurements exclude setup and assume ready Rust strings. Reproduce
the comparison with `python3 lab/scorecard.py --test density-documents --all-methods`.

## One question about sampling

Suppose a large document starts with prose, has a long table in
the middle and ends with code. A short sample can pick up too many
or too few rows of the table. More bytes give us a better view of
the mix, at the cost of more lookups. We tried a different way to
spend those cycles.

1. Take a narrow sample and compute the usual Fast score.
2. On exactly the same bytes compute a rough estimate with three
   tables of 16 signed bytes each. Two tables price the high and
   low halves of a byte. If the byte repeats its left neighbor,
   the third table supplies the entire price.
3. Use the same cheap tables to score a wider view of the text.
   Subtract the narrow rough price per byte from the wide one.
   Add that difference to the narrow Fast price per byte.
4. Extend the adjusted estimate to the interior. Keep the real
   endpoint scores.

For example, suppose the Fast sample suggests 300 tokens per
1,000 bytes. The rough estimate sees 340 on the same sample and
320 over the wider view. The result is 300 + 320 − 340, or 280
per 1,000 bytes. A consistent offset in the rough calculation
cancels. Differences in its mistakes between the two views still
affect the result.

This is a form of a control variate. It helps when the rough and
detailed calculations agree about **how much denser** one region is
than another. The [Rust implementation](../lab/density.rs) uses integer
arithmetic. It divides the difference and the wide term separately,
truncating toward zero in 1/4,096 of a token. It rounds once after
adding the two endpoint prices.

## The role of SIMD

Our [earlier SIMD trial](v2.md) computed hashes in parallel and
then retrieved scores from ordinary tables. This time all 48
prices fit into three 16-byte vectors. The [Fearless SIMD
loop](../lab/density_simd.rs) uses a shuffle within each vector
to price 16 bytes together. Consecutive blocks go into two groups
of eight signed 16-bit sums. At 4,096 input bytes a lane sees at
most 256 prices in the range −128 through 127. The horizontal sum
widens to 32 bits. The constructor rejects tables that can overflow
when a pair of prices is added.

The vector code uses one thread. The lab binary supplies the SIMD
implementation to the generic Rust loop. The normal crate has no
new dependency. A separate scalar implementation allows a check on
both the answers and the cost of doing the same work without explicit
SIMD. The [unit test](../lab/density_simd.rs) compares partial sums
over all adjacent byte values at the host SIMD level and in software.

## Fits and controls

The [fit](../lab/density_fit.py) uses the 894,014 earlier calibration
texts, taking complete 16-byte interiors with both real neighbors.
Fast supplies the fixed-point target on each block. A least-squares
fit adds a diagonal penalty of 64. Starting from rounded coefficients,
a coordinate update takes only steps that improve the integer
objective. Prices are in 64ths of a token.

We kept three sets of prices to separate what to predict from how
many inputs the calculation needs.

* **Block prices** learn the cost of each of 5,363,819 blocks.
* **Paired prices** predict how much more one block costs than
  another in the same text. Each block is paired with the block
  half a text away, wrapping around within that input. This gives
  5,265,036 directed comparisons. A text with one block contributes
  no information about the differences. The original block fit
  still gets to see it.
* **One table** learns the same differences from just the high
  four bits of each byte. The loop can drop the low bits, the
  previous byte and the repeat check. The 16-byte table holds both
  positive and negative prices. Only their relative values matter.

These sizes refer to the correction alone. Every adjusted variant
still needs the 17 MiB of Fast parameters for its detailed sample.

## Which bytes count?

* Below the sample limit we return the full Fast result. The detailed
  samples cover 512, 1,024 or 2,048 bytes in 16-byte windows. The
  endpoints are separate. A 512-byte budget first samples at a total
  size of 517 bytes.
* The wide estimate covers the aligned interior through 2,048 or
  4,096 bytes. For a longer interior it uses 64-byte windows. All
  windows use their true left neighbor. Both passes use the existing
  deterministic offsets. The wide pass can revisit the narrow bytes.
* Narrow controls omit the cheap adjustment but use the same detailed
  samples. The regular Fast candidate uses its own 2,048-byte policy
  with 32-byte windows. The coarse control uses the wider pass alone
  in the sampled interior, keeping the same edges, run checks and
  ordinary Fast behavior through 516 bytes.

This is a validation study on previously used workloads. All
comparisons use a ready Rust estimator. The [arithmetic check](../lab/density_audit.py)
reproduces the offsets, table indices, endpoints, integer divisions
and final counts independently in Python. The [report](../lab/density_report.py)
checks every control against its earlier output and verifies
the scalar and SIMD predictions agree before summarizing them.

[Parameters](../lab/density_parameters.json) · [Measurements](density.json) · [Reproduction](../lab/POLICY.md#compare-simd-and-scalar-corrections)
