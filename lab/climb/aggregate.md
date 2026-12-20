# Estimating a corpus total

This follow-up asks whether approximate counts have a useful role in a job with many documents. The task is to estimate the **sum** of all raw token counts in a collection. It does not require an estimate for each item. Counting once with full Tocolo is exact in this experiment. If that meets the time and energy budget, stop there.

The panels have already been inspected in the primary comparison. This is a diagnostic on fixed data. No coefficients change. Compare a complete count, the unadjusted sum from each estimator, and a small sample of exact counts using each estimator as a proxy. Also give full Tocolo a strong baseline using only UTF-8 byte lengths as the proxy. This lets it learn tokens per byte on the fly. No dedicated estimation package is necessary in that case.

## Method

1. Bin by the bit length of a string's UTF-8 byte count. Empty text gets its own bin. For example, bytes 64 through 127 form one bin.
2. In each bin of N texts, choose a simple random sample without replacement of approximately N/32, rounded up, with at least two when available. Give the length-only approach a second comparison at N/12. Use matched draws for every proxy at the same sampling rate.
3. For each bin, sum the proxy across the collection. Multiply that sum by the ratio of exact tokens to proxy units in the sample, rounding half up. Use the sample mean times N if the denominator is zero.
4. Sum the resulting integers across bins. A ratio estimator can be biased, especially with a small sample or a poor proxy. Record signed error as well as median, p95 and maximum absolute percentage error. These results concern a total, never the error on an individual document.

Simulate 1,024 draws per panel on 19 fixed profiles. Keep the same random positions across profiles. For unadjusted totals each profile contributes just one value. Pooled percentiles weight profiles equally. They describe random sample selection on these particular collections. They do not predict uncertainty on a new source.

Time the whole operation in Rust on the everyday, mixed and longform panels using GPT-5.5. Include building the bins, computing the proxy, selecting the sample, running full Tocolo and aggregating the result. Reuse the counters. One process uses one deterministic seed throughout to check correctness, with different seeds in three fresh processes. Compare simple loops against the default thread pool. The Python replay must reproduce every measured integer result before acceptance. Report costs per input by dividing time and task energy by the full number of texts. These costs represent throughput.
