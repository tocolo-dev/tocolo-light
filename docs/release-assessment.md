# When is Tocolo Light worth using?

**Keep full Tocolo as the default. Hold a separate general-purpose Light release.** A developer who already has the right counter can get an exact answer for a few extra microseconds on average in the mixed prompt test. The case for Light improves when the same process makes many independent estimates, especially on large inputs, and the caller can tolerate occasional large misses.

This report covers raw UTF-8 text on one Apple M5 Max. Use full Tocolo with a supported exact tokenizer for a final prompt or hard context limit. Account for the request template, media, tools and provider-specific charges separately. This experiment does not establish accuracy for those items.

## What changed

[The primary candidate](../lab/climb/indexed.rs), called `five` in the data, learns how much each pair of input bytes contributes to the count. It reads a score for three neighboring bytes and adds one signed correction. The second lookup combines a four-byte hash with four bits of the byte on its left. Both addresses are available at once, so the CPU can fetch the scores independently. There is no vocabulary search or token sequence.

- Through 128 bytes it averages the two possible starting positions of the pairs. This matters for commands. Above that it skips the second pass.
- On long text it spreads 32-byte blocks across the input. The scoring budget grows from 4 KiB to 8 KiB at 32 KiB and to 16 KiB at 128 KiB. A few extra bytes supply context at the edges. The cap bounds work on a huge string, but an unusual stretch between samples can be missed.
- The [fit](../lab/climb/neighborhood.py) used 894,014 permitted calibration texts and 95,138,739 overlapping windows. Rare combinations inherit the older four-byte estimate. The library does not train or download anything at runtime.
- This version is a lab worker with two 16 MiB tables per active profile. The experimental loader also reads a 1 MiB prior. A product would need a distribution plan for the weights. Size matters here mainly because of startup, memory locality and supporting many profiles.

**The Rust alternative that can be used today** on this branch is [Specialized](../src/v3/specialized.rs), behind the `experimental` feature. It derives tables from existing v3 data once using 18.25 MiB of caller-owned storage. On long inputs it scores the base on both blocks of each pair and doubles the extra corrections on one deterministically chosen block. The [editing API](../src/v3/editable.rs) is also opt-in. All existing modes and binding outputs are preserved. See the [lab guide](../lab/climb/README.md) for API examples and local replay requirements.

## Fresh test

The [choice and data hashes](../lab/climb/PROTOCOL.md) were recorded in `6ebf108` before scoring. There are 5,847 new texts, each counted with 19 tokenizer profiles, giving 111,093 comparisons. Regular Tocolo agreed with independent local references on every one. The default sampled API reported an exact fallback in every case. The profiles include o200k, cl100k, Gemma 4, Llama, Qwen, Kimi, Mistral, GLM and others. Seven families represented by proxy labels in earlier research are excluded.

**Weighted absolute percentage error (WAPE)** is the sum of the absolute token misses divided by the sum of the correct counts. Large texts contribute more. The last two columns answer different questions. The first counts profiles whose WAPE was at most 5% on that workload. The second counts individual estimates within 5%, including only texts with at least 20 reference tokens. On very short commands, being one token off often exceeds 5%.

| Fresh panel | Texts | Light five WAPE, 95% interval | Bytes ÷ 4 | Characters ÷ 4 | Profiles ≤ 5% | Individual counts within 5%, 20+ tokens |
|---|---:|---:|---:|---:|---:|---:|
| Commands in 12 languages | 3,072 | 4.18% (4.04–4.32) | 27.78% | 35.66% | 13/19 | 90.3% |
| Chat, forum and SQL | 2,560 | 2.01% (1.90–2.13) | 21.37% | 21.28% | 19/19 | 90.7% |
| Long documents | 55 | 2.43% (2.13–2.75) | 19.65% | 66.33% | 16/19 | 81.3% |
| Rust source files | 160 | 1.69% (1.39–1.97) | 14.58% | 14.63% | 19/19 | 95.3% |

Both divide-by-four baselines round up. Character count is the number of Unicode scalar values. Intervals use 4,000 paired resamples of the source rows, keeping translations of a command together and the 19 profiles fixed. The documents panel has only 55 source documents, mostly news and stories. These are new draws from known collections. They do not establish generalization to every new source.

**What a miss looks like.** Across all command lengths, 55.9% of estimates were exactly right and 93.6% were within one token. About 40% missed the 5% relative target when short inputs were included. For mixed text the 95th percentile absolute miss was 26 tokens. For documents it was 559. The largest document miss was a news item at 7,391 tokens under Kimi, estimated as 8,342. In Rust the greatest absolute miss was 1,107 tokens on a 24,894-token file. Underestimates reached 197 tokens on mixed text and 350 on code. A safety margin can fail in either direction.

[Per-panel errors](../lab/climb/results/heldout.csv) · [Per-profile errors](../lab/climb/results/heldout_families.csv) · [Extreme cases](../lab/climb/results/tails.csv) · [Paired intervals](../lab/climb/results/uncertainty.json)

### Which estimator improved?

All numbers in this table pool the 19 profiles by reference tokens within each fresh panel. The right column counts individual profile and panel combinations at or below 5%, without rounding.

| Estimator | Commands | Mixed | Documents | Rust | Passing cells |
|---|---:|---:|---:|---:|---:|
| Prior lab Selective | 4.58% | 2.41% | 2.35% | 2.01% | 67/76 |
| v3 Selective | 5.23% | 2.06% | 1.93% | 2.27% | 64/76 |
| Five, one alignment | 4.67% | 2.03% | 2.43% | 1.69% | 64/76 |
| **Five, two alignments on short text** | **4.18%** | **2.01%** | **2.43%** | **1.69%** | **67/76** |
| Specialized | 4.63% | 1.93% | 1.77% | 2.10% | 67/76 |
| Hybrid | 3.97% | 1.96% | 1.77% | 2.06% | 71/76 |
| Precise | 3.97% | 1.93% | 1.92% | 2.15% | 71/76 |

Five had clearer gains over v3 Selective on commands and code. The mixed-text difference was small enough that its paired interval included zero. The document regression was clear, with 0.31–0.68 percentage points more weighted error. Compared with the faster prior lab Selective, five improved on commands, mixed text and code, with inconclusive results on documents. Averaging the two alignments gained 0.49 points on commands but only 0.02 points on mixed text.

Hybrid uses a tagged six-byte correction while the input fits the scan budget and Specialized thereafter. Precise instead switches to v3 Balanced. Both combine multiple sets of weights or implementations. They are useful controls for how much accuracy is available. On the [ten older validation panels](../lab/climb/results/validation_families.csv), five passed 185 of 190 cells, v3 Selective 187, and Specialized and Hybrid 189 each. These panels guided development.

### Could one model-free function replace the model argument?

For one fixed string, the median of the 19 correct counts minimizes the sum of absolute misses across those profiles. Grant a hypothetical counter access to all those answers at evaluation time. Even it [cannot beat](../lab/climb/results/heldout_blind.csv) **16.15%** WAPE on commands, **18.12%** on documents and **5.94%** on Rust with one answer per string. The lower bound on mixed text is **2.07%**. v3 Universal achieved 19.23%, 18.79%, 6.36% and 3.10% respectively. The bound depends on this exact set of profiles and how they are weighted. A caller who knows the tokenizer family can do much better.

## Time in the same units as the decision

Each row below uses the same **GPT-5.5 profile** for time, energy and error. These are warm in-memory Rust operations on the fresh texts. They exclude request construction, string conversion, bindings, inference and network traffic. They measure throughput per text by timing a loop over the workload. They are not single-call latency percentiles.

| Fresh panel | Full Tocolo | Light five | Speedup | Full / Light CPU energy per call | Light WAPE |
|---|---:|---:|---:|---:|---:|
| Commands | 0.782 µs | 0.044 µs | 17.8× | 4.71 / 0.35 µJ | 5.25% |
| Mixed | 4.012 µs | 0.347 µs | 11.6× | 24.18 / 2.58 µJ | 2.05% |
| Rust | 23.43 µs | 0.919 µs | 25.5× | 162.24 / 6.97 µJ | 1.75% |
| Documents | 762.47 µs | 2.587 µs | 294.7× | 4,601.18 / 19.55 µJ | 1.53% |

Three rows meet both original goals. Commands miss the accuracy goal. The document speedup comes mainly from bounded sampling. The mixed workload costs about **3.67 seconds less per million sequential calls** and saves an estimated **21.6 joules**. On 1,000 documents the same calculation saves about **0.76 seconds**. These are linear extrapolations at measured warm throughput. The batch API changes the arithmetic.

The baseline matters. On the mixed panel a length already held in memory divided by four took around 0.7 ns, close to the loop overhead. Five is hundreds of times more expensive. Counting Unicode scalars then dividing by four took 37 ns, making five about 9.3× as expensive. A byte length is available in constant time on Rust strings. Computing a scalar count has to inspect the text.

### Repeating the comparison across models

For the same 13,169 earlier everyday texts the median length was 129 bytes and the mean was about 620. Every row uses its own full tokenizer. The results include multiple modern tokenizer families, although many model names share one tokenizer. Within this comparison, linear extrapolation of the serial time saved per million calls in seconds is numerically the same as microseconds saved per call.

| Family representative | Full | Five | Speedup | Full / five energy | Five WAPE |
|---|---:|---:|---:|---:|---:|
| GPT-5.5 | 5.142 µs | 0.257 µs | 20.0× | 31.75 / 1.88 µJ | 1.87% |
| Gemma 4 | 3.249 µs | 0.256 µs | 12.7× | 19.92 / 1.89 µJ | 1.88% |
| Llama 4 | 5.541 µs | 0.257 µs | 21.5× | 34.45 / 1.89 µJ | 2.01% |
| Qwen 4 | 5.824 µs | 0.260 µs | 22.4× | 36.24 / 1.88 µJ | 2.08% |

The same speed target does not hold at every size. On the matched GPT-5.5 size sweep, 64-byte texts took 302 ns for full Tocolo, 51 ns for five, and 26 ns for its single-alignment variant. At 4 KiB the full and five times were 40.78 µs and 1.53 µs. Fixed-size prefixes are a controlled diagnostic. Different writing systems and content types can have very different costs at the same length.

Default full Tocolo sampling used the exact fallback on every test through 128 KiB. At 256 and 512 KiB the sampler ran on every row and had [1.89% and 0.82% WAPE](../lab/climb/results/by_size.csv) respectively. There are only 12 prefixes at each of those two sizes.

[Matched accuracy, time and energy](../lab/climb/results/paired.csv) · [Process ranges and CPU work](../lab/climb/results/timings.csv)

### Startup and batching

[Startup](../lab/climb/results/activation.csv) measures construction through the first count inside a fresh process. Medians are over nine launches per method per profile with short pauses between processes. Operating system file caches may be warm. These are cold library instances, excluding operating system process launch.

| Method | GPT-5.5 | Range of medians across four models |
|---|---:|---:|
| Full Tocolo | 14.79 ms | 8.24–44.32 ms |
| v3 Selective | 0.102 ms | 0.094–0.112 ms |
| Five with local weights | 5.13 ms | 3.51–5.88 ms |
| Specialized including expansion | 25.07 ms | 23.68–28.41 ms |

When the application already has a warm full counter, the extra 5.13 ms to activate five takes roughly 1,400 mixed-text estimates to repay at 3.67 µs saved per call. If the caller must count every candidate exactly at the end, adding Light just adds work. A short-lived process needing only a rough preview is one case where v3's low startup cost matters.

For the batch test, the Rust workers materialize the same number of outputs for each method and verify each against the serial results. The list is shuffled once. Each group uses a fresh process and the default thread pool unless stated. Values below are **per text** for GPT-5.5, including batch scheduling and returning a vector.

| Workload and batch size | Tocolo batch | Five serial | Five parallel | Estimated CPU energy per text in the same order |
|---|---:|---:|---:|---:|
| Everyday × 16 | 5,336 ns | 289 ns | 2,690 ns | 31.63 / 1.84 / 46.02 µJ |
| Everyday × 256 | 875 ns | 287 ns | 195 ns | 32.19 / 1.85 / 5.08 µJ |
| Everyday × 4,096 | 426 ns | 285 ns | 49 ns | 23.47 / 1.80 / 1.98 µJ |
| Short commands × 256 | 659 ns | 38 ns | 189 ns | 4.00 / 0.31 / 3.98 µJ |

The exact batch API takes the large-batch gap down to 8.7× against parallel five. At that batch size, a **four-worker** pool used 78.6 ns and 1.83 µJ per text for five, versus 1,419 ns and 29.36 µJ for full Tocolo. The default pool used about 16 cores' worth of task time on both sides. Single-threading wins for short batches. For independent documents, parallelize across a substantial batch when latency matters. Keep single-text estimation serial. On the 512 KiB sweep, the full counter itself benefited from multiple cores, reducing time from 4.87 ms to 0.89 ms. Five took about 9 µs either way.

## What application tests change

**Hard limits.** The fastest correct operation may be a limit check. On 13,169 everyday texts with a 32-token budget, GPT-5.5 `Counter::fits` took 1.43 µs per item instead of about 5.2 µs for a full count and comparison. Every result agreed. v3 Selective alone admitted 80 texts that were too long and rejected 94 that fit. Rechecking full counts in a ±10% band still made two false admissions and 14 false rejections at 0.62 µs per item. Verifying *every* potential acceptance avoided all false admissions, but still lost 14 valid texts and took 1.04 µs.

Across the 19 profiles on the same workload, even five with the ±10% band let 18 oversized texts through and dropped 141 texts that fit. The GPT-5.5 128-token test happened to have zero mistakes with the v3 band. That is not a guarantee. For a safe final submission, verify the entire selected request. [Threshold results](../lab/climb/results/screen.csv) · [One-token boundary stress](../lab/climb/results/limits.csv)

**Editing.** With one exact raw count of the original, Light can estimate only the change in score. Keeping the unrounded original prevents repeated rounding drift. An edit site reads up to 67 bytes of UTF-8 context on each side and the removed text when created, then only the replacement. Split summaries also handle repeated characters, byte pairs and common separators across a join.

The strongest low-cost alternative in this test used the existing full counter on the replacement and about 16 bytes of context on either side. Subtract the token count of the old region and add the count of the new one. This is an **approximate document count**. Changes can affect token boundaries farther away. The recorded `exact_seam` name refers to how the small region itself was counted. The timing includes joining the new region into a string and assumes the old regional count is cached.

| Change | Mean absolute miss, v3 whole estimate | Light edit site | Local Tocolo difference |
|---|---:|---:|---:|
| 112,404 single-character insertions | 7.32 tokens | 0.240 | 5 one-token misses |
| 112,404 larger insertions, deletions or replacements | 7.61 tokens | 0.788 | 2 one-token misses |
| 36,708 synthetic repeated-pattern edits | 71.47 tokens | 2.531 | 0.279 tokens on average |

The first two sets use 1,972 base texts with three changes each across 19 profiles. The synthetic set includes digits, punctuation, whitespace, Unicode and repeated strings. Light's largest site miss there was 156 tokens. The local Tocolo difference missed by up to four. Never use either shortcut as a proof of fit.

On 128 KiB templates, preparing two full Light summaries cost about 233 µs. Preparing an edit site cost 0.238 µs. After setup a new replacement took 0.160 µs, the local Tocolo difference took 0.520 µs, full `recount` took 26.6 µs and regular counting took 93.0 µs. These timings assume the original count already exists. Full recount received the updated string preassembled. If an application already ships Tocolo, the local approximation with a final exact recount is attractive.

**Streaming.** For 96 messages split into 11,654 chunks of up to 12 bytes each, v3 Light cost 3.57 µs per whole message while giving updates after each chunk. Tocolo with incremental updates cost 14.13 µs. Feeding the full counter without interim results took 4.22 µs. Concatenating the chunks and counting once took 3.85 µs. Final Light counts missed by 4.91 tokens on average across the four tested profiles. If only the final result matters, use the full counter.

[Revision errors](../lab/climb/results/revisions.csv) · [Workload sizes](../lab/climb/results/scenes.json)

## Can existing Tocolo do most of this?

Two follow-up tests used the same first panels after inspecting them. They change how much work goes to the exact tokenizer. They are diagnostics, so do not treat these as independently confirmed thresholds.

**Use a smaller sample within full Tocolo.** For large documents this is the first option I would try in an application that already ships Tocolo. The [Rust worker](../lab/climb/alternatives.rs) uses `SampleOptions { min_strata: 8, max_strata: 8, window_bytes: 128, ..SampleOptions::default() }`. It keeps the normal fallback rules. Below are the proportions counted exactly, the error across all 19 profiles **including** exact results, and a separate GPT-5.5 timing comparison within that worker.

| First panel | Exact fallback | WAPE, all profiles | GPT-5.5 exact → sample | GPT-5.5 sample WAPE |
|---|---:|---:|---:|---:|
| Commands | 100% | 0% | 0.76 → 0.75 µs | 0% |
| Mixed | 89.96% | 1.85% | 4.01 → 2.47 µs | 1.75% |
| Documents | 1.82% | 3.01% | 744 → 39.1 µs | 2.45% |
| Rust | 58.75% | 3.83% | 23.31 → 7.02 µs | 3.56% |

All 76 panel and profile combinations were within the weighted target. On mixed text, WAPE rose to 3.22% when restricted to the estimated portion. Sampling only four windows of 64 bytes went too far, with pooled WAPE of 5.70% on mixed text, 5.21% on documents and 8.88% on Rust. Sampled counts remain unsuitable for a hard limit.

**Send inputs of 128 bytes or less to full Tocolo and use v3 Selective for the rest.** This also reached 76/76, with respective WAPE of 0.19%, 1.92%, 1.93% and 2.27%. It required the exact tokenizer for 97.8% of commands and 53.7% of mixed texts. Speedups over regular GPT-5.5 counting were 1.08×, 5.23×, 150× and 12.7×. The extra dependency looks expensive to maintain for callers mostly counting short strings.

[All routing and sampling results, including estimated-only error](../lab/climb/results/alternatives.csv)

## Where the implementation got faster

The six-byte correction looks up a two-byte entry. A tag checks whether it belongs to the current neighborhood. Reading a signed 16-bit value in one operation lets the CPU extract the score with an arithmetic shift and mask it to zero on a tag mismatch. We verified unchanged counts for Six, Specialized and Hybrid on 3,818,436 paired text and profile cases per implementation across validation, the first test and the size sweep.

- For Six, time on the GPT-5.5 everyday panel went from 961 to 411 ns per text, and estimated CPU energy fell from 6.62 to 2.95 µJ. On mixed text time went from 1,379 to 567 ns. On the earlier longform panel it went from 11.26 to 4.22 µs. The [packed version](../lab/climb/indexed.rs) stays in the lab.
- For Specialized the change helped on commands (77.5 to 70.9 ns) and hurt on everyday text (366 to 391 ns), mixed text (470 to 499 ns) and Rust (1.19 to 1.27 µs). The library keeps the earlier implementation. The [side-by-side benchmark](../lab/climb/alternatives.py) preserves both variants.

## A better fit for estimation — a collection total

For corpus planning, a developer may want one total before running a large job. Group texts by byte length in powers of two. Sum a cheap estimate over all texts and count a random sample exactly in each group. Multiply that group's estimate by the exact-to-estimated ratio observed in its sample. For a fair comparison, the simplest baseline uses just the byte lengths, calibrated with the very same sample.

The following values are the **95th percentile of the absolute percentage error of the entire total**. Each column uses 1,024 samples without replacement on each of 19 fixed profiles, pooled with equal profile weights. The sample size is about 1 in 32, rounded up with a minimum of two per group when possible. These percentiles describe sample selection on these fixed collections. They cannot guarantee the error on new sources or on any one text.

| Collection | Counted exactly | Calibrated byte length | Calibrated v3 Selective | Calibrated five | Calibrated Specialized |
|---|---:|---:|---:|---:|---:|
| Earlier everyday | 417 / 13,169 | 3.22% | 0.46% | 0.40% | 0.44% |
| First mixed | 87 / 2,560 | 4.82% | 0.94% | 0.93% | 0.90% |
| Earlier longform | 16 / 309 | 18.58% | 1.64% | 1.82% | 1.58% |

Even with about one in twelve texts counted exactly, calibrated length alone had p95 errors of 2.03%, 3.03% and 11.24%. Simply summing five without calibration had p95 errors across the 19 profiles of 1.01%, 1.54% and 3.88%. The existing v3 Selective weights are competitive here. The larger learned tables are optional.

These are **whole-collection times** using warm GPT-5.5 counters, including grouping, sampling and aggregation. Each method uses the default parallel pool. The last column divides the measured process energy estimate by the total number of texts.

| Collection | Exact batch | Calibrated v3 Selective | Calibrated five | Exact / calibrated five CPU energy per text |
|---|---:|---:|---:|---:|
| Earlier everyday | 4.905 ms | 1.112 ms | 1.009 ms | 22.52 / 2.90 µJ |
| First mixed | 0.886 ms | 0.410 ms | 0.358 ms | 17.40 / 4.56 µJ |
| Earlier longform | 15.79 ms | 2.238 ms | 2.077 ms | 3,227 / 232 µJ |

With a serial outer loop, exact versus calibrated five cost 68.29 versus 7.03 ms, 10.64 versus 1.30 ms and 222.49 versus 11.37 ms respectively. The exact batch API makes the gain substantially smaller. A bulk tool only helps when an approximate total is itself the end product or avoids work later.

The [standalone Rust example](../examples/corpus_total.rs) uses v3 Selective with an exact-count callback, a two-pass sampler and fixed storage. It uses a different random sequence and selection routine from the timed worker. Run `cargo run --release --locked --offline --example corpus_total` to try it on the included 80-text fixture. It looks up 13 exact counts and estimates 1,002 tokens against a true total of 1,024. The fixture illustrates use and has no role in the table above.

[Method and sampling design](../lab/climb/aggregate.md) · [Error distributions and maxima](../lab/climb/results/corpus.csv) · [Timing and energy](../lab/climb/results/timings.csv)

## A second test on different text

At `0b2a7ed` we [froze one new rule](../lab/climb/replication.md) before counting the [second sample](../lab/climb/replication.json). The rule, called `tier`, uses the more detailed packed Six through 128 bytes, then the original Five. It uses 37 MiB per active profile. No thresholds or weights changed during this repeat. Every count was verified against the corresponding component.

There were 5,139 new texts and 97,641 independent comparisons across the same 19 profiles. Regular Tocolo agreed with the local reference for each one. These were 144 previously unused commands in 24 languages, 1,536 other chat, forum and SQL examples, 76 contexts from five other LongBench sources, and 71 Rust files from three different crates. The first two categories reuse archives from the first test. The latter two change sources.

| Estimator | Commands | Mixed | Documents | Rust | Profiles × panels at ≤5% WAPE | Also ≥10× faster, timed subset |
|---|---:|---:|---:|---:|---:|---:|
| v3 Selective | 4.45% | 2.06% | 1.46% | 1.80% | 67/76 | 8/16 |
| Specialized | 3.99% | 2.00% | 1.28% | 1.18% | 69/76 | 8/16 |
| Five | 3.56% | 1.96% | 1.36% | 1.86% | 69/76 | 12/16 |
| Packed Six | 3.37% | 1.94% | 1.23% | 1.26% | 71/76 | 9/16 |
| Tier | 3.41% | 1.96% | 1.36% | 1.86% | 70/76 | 11/16 |

The first four numbers in each row pool the 19 profiles by reference tokens. The last column evaluates both goals together on **the same four timed profiles** (GPT-5.5, Gemma 4, Llama 4 and Qwen 4) for each of the four panels. Despite good pooled numbers, **all four** timed profiles missed the short-command accuracy goal with both Five and Tier. Tier landed between 5.009% and 5.593% on those profiles. It also reached only 9.71× on Qwen 4 mixed text. Weighted averages can obscure exactly the models a developer wants to use.

Tier reduced command error versus Five by 0.15 percentage points (95% paired interval for the reduction, 0.09–0.22 points). For mixed inputs the change was +0.003 points, with an interval from −0.002 to +0.007. On documents and Rust the outputs were identical to Five by design. Among all command estimates with Tier, 93.6% were within one token yet 36.3% missed by more than 5%. The biggest underestimate on the mixed panel was 205 tokens.

For a repeat mixed GPT-5.5 prompt, full Tocolo took 4.006 µs, Five 0.321 µs, Tier 0.379 µs and Six 0.552 µs. Estimated CPU energy was 23.58, 2.54, 2.76 and 4.13 µJ respectively. All three approximations had 1.97–1.98% WAPE. On commands Five took 45 ns and Tier 71 ns. **Keep Five as the speed candidate.** Six has a stronger case for accuracy, especially on the new Rust files. The small improvement from adding a separate Tier policy would not justify one more user-facing option.

[Second test errors](../lab/climb/results/repeat.csv) · [Profile detail](../lab/climb/results/repeat_families.csv) · [Large misses](../lab/climb/results/repeat_tails.csv) · [Uncertainty](../lab/climb/results/repeat_uncertainty.json) · [Matched measurements](../lab/climb/results/paired.csv)

### The strongest full-only alternative for collection totals

The [parallel follow-up](../lab/climb/corpus.rs) changed the decision on bulk estimation. It gives each method the whole collection and asks for just the sum. The exact column uses Tocolo's batch API. The next two sum independent sampled Tocolo counts using the existing Rayon pool, including all exact fallbacks. The last three sum Light estimates directly with no calibration. These are separate measurements on the same data, in milliseconds for GPT-5.5.

| Collection | Exact | Four × 64 B | Eight × 128 B | Light Tiny | v3 Selective | Five |
|---|---:|---:|---:|---:|---:|---:|
| Everyday | 4.886 | 3.010 | 4.635 | 0.262 | 0.639 | 0.517 |
| Mixed | 0.884 | 0.314 | 0.541 | 0.077 | 0.225 | 0.161 |
| Longform | 15.702 | 0.383 | 0.989 | 0.048 | 0.316 | 0.245 |

On the 309 long texts, full Tocolo with four 64-byte windows took **0.383 ms** compared with 2.06 ms for calibrated Five in the same worker. Their respective estimated energy costs were 66 and 236 µJ per text. The full sampler's worst absolute error on the **total** across the 19 profiles was only 0.39%, despite 6.20% pooled error on **individual texts**. Positive and negative misses canceled. In contrast, on the everyday collection calibrated Five was about three times faster than four windows, with 0.40% p95 total error.

Smaller or more uniform collections can behave differently. These are 95th percentiles of absolute total errors over 1,024 matched random subsets of each size and the 19 profiles. Selection is without replacement within a subset. The same text can appear in multiple subsets.

| Collection | Texts per draw | Four × 64 B | Eight × 128 B | Light Tiny | v3 Selective | Five |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 16 | 7.82% | 3.63% | 7.18% | 2.97% | 3.15% |
| Mixed | 256 | 2.26% | 0.93% | 3.40% | 1.62% | 1.83% |
| Longform | 16 | 4.69% | 3.41% | 6.82% | 3.42% | 4.70% |
| Longform | 256 | 0.61% | 0.99% | 4.82% | 2.95% | 4.17% |

Grouping by source exposes a failure hidden by random draws. On just 13 files from the `bytes` crate the p95 error across profiles was 21.25% for the smaller sampler, 7.17% for the larger sampler and 3.06% for v3 Selective. Tiny has an attractive throughput advantage, with credible uses in rough planning. On the longform set, even at 64 documents its p95 total error was 5.35%.

**Can the application set the model just once?** Using Light Universal as the proxy and supplying the model only to the exact callback gave 1.31%, 1.09% and 7.87% p95 total errors on everyday, mixed and longform respectively, using the same calibration sample as above. Raw Unicode scalar lengths as the proxy led to 7.12%, 4.84% and 14.59%. A bulk estimator benefits from knowing the family even when it can query an exact counter.

[All profile totals](../lab/climb/results/controls.csv) · [Subsets and individual sources](../lab/climb/results/subsets.csv) · [Parallel measurements](../lab/climb/results/timings.csv)

## Measurement audit

The first two tests and application checks used **256 accepted trial groups**. There were 252 warm worker runs and four startup groups with nine launches for each of four methods. Warm results use three fresh processes, five shuffled rounds per method per process, then the median of process medians. The [timing file](../lab/climb/results/timings.csv) includes the fastest and slowest process medians. A small difference on one CPU may reverse on another.

- The [monitor](../lab/climb/quiet.py) sampled all 18 logical CPUs and checked for compilers, build tools and other Tocolo or Lexcount workers. It required at least three seconds at or below 15% total utilization before starting. During a trial it subtracted only observed CPU time of the local benchmark process across successive samples, allowing up to 18% background utilization. An overlap, missing coverage or a gap above 0.6 s invalidated the whole trial. The observer did not change any other job.
- [Rechecking the trace](../lab/climb/timings.py) found **zero observed overlapping compilers or other Tocolo tests** in accepted groups. Median background load across trials was 4.17%, peak estimated background 17.95%, maximum observation gap 0.326 s. Total machine load including the benchmark's own parallel work reached 79.35%. Activity shorter than the sampling interval can be missed.
- The 256 groups followed 66 discarded attempts, plus seven discards in an abandoned startup pilot. We restarted the startup comparison with short pauses outside the timed region. No discarded timing entered a median.
- The host was an Apple M5 Max running macOS 27.2.1, with Rust 1.100.1 for `aarch64-apple-darwin`. [The build script](../lab/climb/build.py) verifies a separate export of Tocolo 2.1.0 at `727ecc034567bf57aceb989735b300f9329d9856`. These comparisons use the parallel and SIMD features, local exact tokenizer data, and `exact_text: true`. Results apply to this snapshot.
- [The energy reader](../lab/energy_meter.c) obtains the macOS process energy estimate (`ri_energy_nj`) across worker threads. One µJ per call is one joule per million calls. This is an operating system estimate of task energy. It excludes other devices, idle attribution, remote inference and whole-system power. Values near loop overhead are especially uncertain.

[Trial-level load and binary hashes](../lab/climb/results/monitor.csv) · [Load summary](../lab/climb/results/load.json) · [Local replay instructions](../lab/climb/README.md)
