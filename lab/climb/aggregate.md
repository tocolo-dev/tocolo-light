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

## Follow-up controls

The first worker is pinned at `b505521`. The second [worker](corpus.rs) checks whether the apparent advantage survives parallel reductions over documents, including with full Tocolo's smaller sample budgets. The exact sum uses both the batch API and a parallel reduction over individual raw counts. The comparison adds direct parallel sums from v3 Tiny, Selective, Universal and Five, together with the full sampler configurations in [the first comparison](alternatives.rs). It also checks new calibration proxies with the same sampling draws. The Unicode scalar length and Universal variants need a model ID only for the exact counter.

In [controls.csv](results/controls.csv), each direct sum per profile is deterministic on that collection and contributes one value. The p95 for these rows in the pooled results is across 19 profiles. For the methods ending in 32 it includes random calibration draws as well. In [subsets.csv](results/subsets.csv), the random draws are instead of the **whole collection to sum**. Use 1,024 draws for each size, without replacement within a draw. Match subsets between methods and profiles. Include one comparison per natural source or locale on the first held-out panels. A source can have as little as one example. This is exploratory analysis of known data. It does not estimate the likelihood of a particular deployment encountering that source.
