# When is Tocolo Light worth using?

> **Status update.** See [docs/v3.md](v3.md) for the consolidated all-26 (+
> `Universal`) L2-resident `v3` architecture (`6.39 MiB` compiled tables,
> `9.23 MiB` `.crate`, `7.21 MiB` full-`v3` Browser WASM, promoted
> `Stream::resume` & `Fragment::averaged_tokens`, and balanced first-pass / cold
> / warm benchmarks). The earlier four-draw study below is preserved for
> provenance.

> **Follow-up.** The [current recommendation](first-pass.md#would-i-release-light)
> covers the 128 KiB Pair128 scorer, [growing requests](agent-counting.md)
> and the cost of checking estimates with an exact tokenizer. The four
> earlier draws and their original recommendations follow.

**Use full Tocolo by default. Hold off on publishing separate Light packages across languages.** A developer who already has the right tokenizer can get an exact count for a few extra microseconds on average in the mixed prompt test. For a limit, use `fits`. For a large collection, benchmark full Tocolo's batch and sampling APIs first. Keep [Segmented](../src/v3/segmented.rs) in the Rust experiment for processes that can skip most exact counts. The [long-context test](#long-contexts-where-the-time-savings-matter-most) gives the strongest reason to keep the work.

**Reuse changes the decision.** Segmented met the combined 10× speed and 5% weighted error goals in **2 of 16 cases on a first pass**, **9 of 16 on a third pass** and **11 of 16 in a sustained loop**. For the mixed GPT-5.5 workload, timing each request separately gave a median saving of **0.58 µs**. The [single-call and reuse checks](#what-if-the-application-calls-once-per-request) explain why publishing one headline ratio would mislead callers.

This report covers raw UTF-8 text on one Apple M5 Max. Use full Tocolo with a supported exact tokenizer for a final prompt or hard context limit. Account for the request template, media, tools and provider-specific charges separately. This experiment does not establish accuracy for those items.

Across the four evaluation draws, full Tocolo's raw counts agreed with independent reference counts in **384,313 comparisons** of 20,227 texts under 19 tokenizer profiles. Earlier draws became development data for later candidates. The scores below identify which results were fresh for each claim.

## Short commands and mixed prompts

**The heuristic improved.** Short commands were the weak point in both earlier tests. With a small addition to the scoring algorithm, all **76 of 76** tokenizer and workload combinations in a new short-text study met the 5% weighted error target. The predecessor, Five, passed 64 and v3 Selective passed 52. For an individual prompt there is still a real risk of a bad count.

The [third draw](../lab/climb/short_inputs.json) was fixed in `19212ee` and the [implementation and protocol](../lab/climb/short_protocol.md) in `a4b73c7`, before scoring. It contains 9,151 new inputs. Each was counted under 19 independent tokenizer profiles. Full Tocolo agreed with the independent references on all 173,869 comparisons. Across the three successive draws this came to 382,603 comparisons. Only the third draw was unseen when selecting Segmented.

Weighted absolute percentage error (WAPE) sums absolute misses and divides by the total number of correct tokens. The table pools the 19 profiles. Intervals use 4,000 resamples of underlying source IDs, keeping translations and profiles together.

| New inputs | Texts | Segmented WAPE (95% interval) | Five | v3 Selective | Bytes ÷ 4 | Characters ÷ 4 | Segmented within one token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Commands, 24 languages | 4,608 | **2.21%** (2.10–2.32) | 3.49% | 4.42% | 30.25% | 40.37% | 95.91% |
| English intent queries | 2,048 | **1.11%** (1.01–1.22) | 2.87% | 3.46% | 17.87% | 17.87% | 99.62% |
| Short OpenAssistant prompts | 1,343 | **3.39%** (3.22–3.56) | 4.69% | 5.20% | 19.81% | 19.45% | 91.06% |
| Chat, forum and SQL | 1,152 | **1.99%** (1.83–2.16) | 2.02% | 2.13% | 20.94% | 20.83% | 63.64% |

**Why it worked.** On inputs up to 128 bytes, the Rust code finds spaces eight bytes at a time. It looks up segments up to 16 bytes long, keeping a leading space with the text that follows. [Calibration](../lab/climb/segment_fit.py) considered 12,456,179 segments from 894,014 training strings. A count had to agree with at least 90% of the aligned observations. Each slot retains the most frequent candidate. A missing entry falls back to Five's local byte scores, reading context on both sides and keeping fractions until the end. The counter has no tokenizer vocabulary or token IDs. Above 128 bytes its results are identical to Five, including bounded sampling. The lab checked the actual Rust API against two separately implemented scanner variants on 3,916,077 development comparisons, then again on the fresh cases.

**Where it helps.** On the 3,980 short commands with an internal ASCII space, error fell from 3.70% to 2.09%. It tied Five at 4.25% on 385 without one. The remaining 243 commands were over 128 bytes. English command error fell from 2.84% to 1.20%, Chinese stayed near 4.70% and Russian still reached 5.51%. A better overall result can hide a weaker language. Mistral Legacy always uses the fallback because its calibration data lack reliable byte alignment. Hash tag collisions can also give wrong counts.

**What the target leaves out.** On short OpenAssistant prompts 8,048 of 25,517 predictions (31.5%) missed by more than 5%. One token can put a small prompt over that threshold. For mixed text the 95th percentile absolute error was 26 tokens, with misses as large as 95 under and 267 over. Earlier [long documents](../lab/climb/results/short_development.csv) passed for only 16 of 19 profiles in the first draw. The new study deliberately concentrates on short text.

[Third test errors](../lab/climb/results/short.csv) · [Profile results](../lab/climb/results/short_families.csv) · [Language breakdown](../lab/climb/results/short_sources.csv) · [Large misses](../lab/climb/results/short_tails.csv) · [Intervals](../lab/climb/results/short_uncertainty.json) · [Local Rust demo](../lab/climb/README.md#running-segmented-locally)

### How much time does an estimate buy?

These are matched GPT-5.5 measurements on the new inputs. Each number is for one raw string in a warm Rust loop. The accuracy column uses the same tokenizer as the timing columns. The energy columns are macOS estimates for the process, including worker threads.

| Workload | Full exact | Segmented | Time ratio | Full / Light energy | Light WAPE | Time saved per million serial calls |
|---|---:|---:|---:|---:|---:|---:|
| Commands | 1,086 ns | 42.8 ns | 25.4× | 5.80 / 0.30 µJ | 3.54% | 1.043 s |
| English intent | 103 ns | 27.5 ns | 3.76× | 0.56 / 0.18 µJ | 1.07% | 0.076 s |
| Short prompts | 588 ns | 50.6 ns | 11.6× | 3.35 / 0.35 µJ | 3.61% | 0.537 s |
| Mixed | 3,729 ns | 323 ns | 11.5× | 22.01 / 2.42 µJ | 2.07% | 3.406 s |

**11 of 16** matched comparisons met both goals, up from 5 for Five. All four timed profiles met both on commands and mixed text. Three did on short prompts, where Gemma 4 was 9.58×. None did on English intent queries. Full Tocolo already took just 73–128 ns per query there. Mixed speedups ranged from 10.68× to 12.63×. On GPT-5.5 mixed text, Segmented consumed about 11% of full Tocolo's estimated CPU energy, saving 19.59 joules per million counts. Byte length divided by four took just 0.67 ns, close to loop overhead, at 22.96% error. Counting Unicode scalars and dividing by four took 35.6 ns at 22.85% error.

**If full Tocolo is already loaded**, Segmented's additional 5.78 ms first count for GPT-5.5 takes about 1,700 avoided mixed counts, 5,500 commands, 10,800 short prompts or 76,000 English queries to recover. Across the four timed profiles the mixed crossover was roughly 1,240–2,470 calls. These estimates divide the startup time by the warm difference. They assume sequential work with the benchmark's input distribution, no additional exact checks and reuse of one counter. If both counters start cold, full GPT-5.5 took 12.57 ms versus 5.78 ms for Segmented and 0.086 ms for v3 Selective. The 36 MiB file may already have been in the operating system's file cache.

The distinction between estimating **instead of** an exact count and adding an estimate **before** one matters more than the ratio. At 1,000 mixed GPT-5.5 inputs per second the projected saving is 3.41 ms each second before rechecks. If all 1,000 still need exact counts, keeping both counters adds about 0.32 ms of work per second. A caller screening a large number of alternatives can benefit by discarding most before exact verification.

**Can callers skip the model?** Requiring one answer for all 19 tokenizers places a mathematical floor of 22.82% on weighted error for this command set, even with access to the correct answers. There was no common integer within 5% on 4,496 of 4,608 commands. Even the four timed profiles alone had an 8.57% floor. For mixed text the 19-profile floor was 2.09% and the existing v3 Universal method reached 3.22%. The [model-free comparison](../lab/climb/results/short_agnostic.csv) includes English queries and short prompts.

**What if we recheck near a limit?** At a 16-token command budget, Segmented admitted 656 oversized cases and rejected 420 valid ones in 87,552 comparisons. Rechecking the 8,844 estimates in the same 10% band as the earlier screening experiment still let 22 through and lost 80 valid cases. A [128-token mixed-text check](../lab/climb/results/screen.csv) happened to have zero remaining errors after rechecking 868 of 21,888 cases. Use an exact check for enforcement.

[Timing and accuracy on identical inputs](../lab/climb/results/paired.csv) · [Time to first count](../lab/climb/results/first_count.csv) · [Measurement audit](#measurement-audit)

### What if the application calls once per request?

The 11.5× mixed-text result measures sustained throughput. A [separate diagnostic](../lab/climb/isolated.rs) timed every input individually in one shuffled pass, with a resident counter. It rotated which of full Tocolo, Segmented and a byte-length baseline went first on each input across three fresh processes. The second condition reads one integer every 64 bytes in an unrelated 8 MiB buffer before each call, outside the timer. This is a stress test for intervening memory activity. It does not guarantee a particular cache state.

| Mixed GPT-5.5 inputs | Full mean | Segmented mean | Ratio of means | Median of paired time saved | Full / Light p95 |
|---|---:|---:|---:|---:|---:|
| One pass, alternating counters | 4.67 µs | 1.00 µs | 4.68× | 0.583 µs | 24.13 / 4.21 µs |
| One pass, 8 MiB between calls | 5.81 µs | 1.41 µs | 4.11× | 0.875 µs | 28.50 / 5.67 µs |

For the 610 strings up to 128 bytes the median paired saving was only **83 ns** in the first condition. This is close to the resolution of the measurement. The timer and byte-length baseline alone had a p95 of 42 ns. On the 288 strings over 1,024 bytes the median saving was **11.17 µs**. Longer inputs explain much of the mean gain. Across the four profiles, mean speed ratios fell to 3.98–5.12× without the intervening reads and 3.77–4.90× with them. These timings include the clock overhead. Use the [raw summaries by input size](../lab/climb/results/isolated.csv) for this question. The energy estimate comes from the sustained-throughput test.

**Does timing every call explain the difference?** A [follow-up](../lab/climb/passes.py) put one timer around each complete serial pass. For each method it counted the same 1,152 mixed texts three times in a row. Construction and input loading finished first. The leading method rotated over three processes. The last column is the earlier sustained loop, measured separately. All entries are time per text on GPT-5.5.

| Method | First pass | Second pass | Third pass | Sustained |
|---|---:|---:|---:|---:|
| Full exact | 4.790 µs | 3.772 µs | 3.826 µs | 3.729 µs |
| v3 Selective | 1.584 µs | 0.662 µs | 0.614 µs | 0.609 µs |
| Segmented | 0.927 µs | 0.400 µs | 0.376 µs | 0.323 µs |
| Full time divided by Segmented time | 5.17× | 9.44× | 10.16× | 11.54× |

The first-pass gap persisted with no per-input clock and no alternating calls. Repeating the same data helped both Light implementations substantially. On the four mixed-text profiles, first-pass speedups for Segmented were 4.60–5.95×. Across all 16 workload and profile combinations the counts reaching 10× were 2, 3 and 9 on the three successive passes. These results do not isolate cache effects, first-touch page costs, CPU frequency or branch prediction. A continuous stream of different inputs can behave differently from repeated sweeps.

[Per-pass results](../lab/climb/results/passes.csv) · [First-pass CPU audit](../lab/climb/results/passes_monitor.csv)

### What to keep

The [Rust implementation](../src/v3/segmented.rs) is a single policy behind the `experimental` feature. It borrows a 36 MiB coefficient pack per family, including 4 MiB for the new lookup. The rest of the cost is the two score tables. Counting stays deterministic, safe, offline, single-threaded and allocation-free. The caller owns the coefficients and can share the same immutable pack between threads. The [loader](../examples/segmented.rs) illustrates use. Before loading, verify its [digest](../lab/climb/segment_packs.json). The checkout contains hashes and generation code. The local packs and calibration texts are excluded from Git.

The new lookup is worthwhile on the short panels. I would keep one fixed policy for evaluation. Taking every other fallback position (`stride`) passed both goals in 12 timed cases yet pushed Mistral Legacy to 32.14% error on English queries. Applying segment lookups through 512 bytes instead of 128 bought only 0.035 percentage points on pooled mixed text. Extending to 4 KiB lowered pooled error further to 1.74%, but GPT-5.5 mixed time rose from 323 to 502 ns and its speed ratio dropped to 7.43×. All of these settings use the same training data.

The biggest product constraint is the need to select a tokenizer family and keep it calibrated. If this proves useful in a high-volume deployment, I would expose it as an optional estimate on the same model-aware counter interface, keeping the exact count and limit check available. Keep the experiment separate for now. No public mode, C ABI, binding or full Tocolo source has changed.

## Long contexts where the time savings matter most

The [fourth draw and protocol](../lab/climb/contexts.md) were fixed at `20ca1be` before scoring. After excluding earlier documents and text overlaps, six of the eleven LongBench collections still had eligible examples. These 90 intact inputs span 2.30 MB of mostly English documents and code, each over 4 KiB and at most 128 KiB. This comparison does not cover every writing system.

The first three numeric columns use the **GPT-5.5** tokenizer on the same 90 inputs. The final column pools all 19 profiles.

| Method | Time per document | Estimated energy | GPT-5.5 WAPE | All-profile WAPE |
|---|---:|---:|---:|---:|
| Full exact | 87.59 µs | 671.4 µJ | 0% | 0% |
| Full default sample | 88.41 µs | 672.5 µJ | 0% | 0% |
| Full sample, eight 128-byte windows | 6.77 µs | 42.8 µJ | 4.32% | 4.41% |
| Light Segmented | 2.06 µs | 15.8 µJ | 1.95% | 2.39% |
| Light v3 Selective | 3.79 µs | 31.1 µJ | 1.89% | 2.21% |
| Light v3 Balanced | 4.81 µs | 38.7 µJ | 1.81% | 2.10% |
| Light v3 full scan | 20.57 µs | 170.1 µJ | 1.34% | 1.51% |

**The existing Light code has a credible role.** Selective reduced pooled error by 0.177 percentage points versus Segmented (paired 95% interval 0.002–0.367). It was 23–27× faster than exact counting across the four timed profiles. Balanced improved error slightly more and still ran 18–21× faster. Both use the existing built-in Light tables. Segmented was fastest among the methods meeting the accuracy target on every profile, at 42.5–48.8×. Its long-input path is unchanged from Five. The extra segment table has no role at these lengths.

**The full sampler is an important alternative.** The default settings fell back to exact counting on all 1,710 comparisons. Eight smaller windows used no exact fallbacks and met the two targets on all four timed profiles. Its overall error hid several weaknesses. On 620 of 1,710 cases the error exceeded 5%, versus 185 with Segmented and 171 with Selective. On each of the LCC, Qasper and English MultiFieldQA subsets, the smaller full sample missed the weighted target for every profile. These subsets contain only 10–16 documents each. On this mix Segmented saved about 85.5 seconds per million serial GPT-5.5 calls versus exact counting, but only 4.7 seconds versus the smaller full sample. Consider the higher error of that sample when deciding whether to add another library.

**A new window correction helped its own baseline.** Estimating short windows independently yielded 4.28% pooled error, biased high by 3.93%. We estimated the effect of cutting text by comparing each window with its two halves and subtracted the extra count. Pooled error fell to 2.39% with +0.93% bias. This cost 12.36 µs on GPT-5.5, versus 5.90 µs uncorrected and 2.06 µs for Segmented. I would leave this variant in the lab.

[All results](../lab/climb/results/contexts.csv) · [Profiles](../lab/climb/results/contexts_families.csv) · [Sources](../lab/climb/results/contexts_sources.csv) · [Intervals](../lab/climb/results/contexts_uncertainty.json) · [Largest errors](../lab/climb/results/contexts_tails.csv)

## The first design, Five

[The primary candidate](../lab/climb/indexed.rs), called `five` in the data, learns how much each pair of input bytes contributes to the count. It reads a score for three neighboring bytes and adds one signed correction. The second lookup combines a four-byte hash with four bits of the byte on its left. Both addresses are available at once, so the CPU can fetch the scores independently. There is no vocabulary search or token sequence.

- Through 128 bytes it averages the two possible starting positions of the pairs. This matters for commands. Above that it skips the second pass.
- On long text it spreads 32-byte blocks across the input. The scoring budget grows from 4 KiB to 8 KiB at 32 KiB and to 16 KiB at 128 KiB. A few extra bytes supply context at the edges. The cap bounds work on a huge string, but an unusual stretch between samples can be missed.
- The [fit](../lab/climb/neighborhood.py) used 894,014 permitted calibration texts and 95,138,739 overlapping windows. Rare combinations inherit the older four-byte estimate. The library does not train or download anything at runtime.
- This version is a lab worker with two 16 MiB tables per active profile. The experimental loader also reads a 1 MiB prior. A product would need a distribution plan for the weights. Size matters here mainly because of startup, memory locality and supporting many profiles.

**An alternative without external packs** on this branch is [Specialized](../src/v3/specialized.rs), behind the `experimental` feature. It derives tables from existing v3 data once using 18.25 MiB of caller-owned storage. On long inputs it scores the base on both blocks of each pair and doubles the extra corrections on one deterministically chosen block. The [editing API](../src/v3/editable.rs) is also opt-in. All existing modes and binding outputs are preserved. See the [lab guide](../lab/climb/README.md) for API examples and local replay requirements.

## First test

The [choice and data hashes](../lab/climb/PROTOCOL.md) were recorded in `6ebf108` before scoring. There are 5,847 new texts, each counted with 19 tokenizer profiles, giving 111,093 comparisons. Regular Tocolo agreed with independent local references on every one. The default sampled API reported an exact fallback in every case. The profiles include o200k, cl100k, Gemma 4, Llama, Qwen, Kimi, Mistral, GLM and others. Seven families represented by proxy labels in earlier research are excluded.

The last two columns answer different questions. The first counts profiles whose WAPE was at most 5% on that workload. The second counts individual estimates within 5%, including only texts with at least 20 reference tokens. On very short commands, being one token off often exceeds 5%.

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

The [original startup experiment](../lab/climb/results/activation.csv) measures construction, first count and disposal of temporary resources inside a fresh process. Medians are over nine launches per method per profile with short pauses between processes. Operating system file caches may be warm. The [newer first-count test](../lab/climb/results/first_count.csv) stops the clock before cleanup and is preferable for a process keeping the counter alive. Both exclude process launch.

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

For a repeat mixed GPT-5.5 prompt, full Tocolo took 4.006 µs, Five 0.321 µs, Tier 0.379 µs and Six 0.552 µs. Estimated CPU energy was 23.58, 2.54, 2.76 and 4.13 µJ respectively. All three approximations had 1.97–1.98% WAPE. On commands Five took 45 ns and Tier 71 ns. Five was the fastest of these three, so it became the basis of Segmented. Six has a stronger case for accuracy, especially on the new Rust files. The small improvement from adding a separate Tier policy would not justify one more user-facing option.

[Second test errors](../lab/climb/results/repeat.csv) · [Profile detail](../lab/climb/results/repeat_families.csv) · [Large misses](../lab/climb/results/repeat_tails.csv) · [Uncertainty](../lab/climb/results/repeat_uncertainty.json) · [Matched measurements](../lab/climb/results/paired.csv)

## The strongest full-only alternative for collection totals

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

**408 trial groups passed the CPU checks.** The four tests and application comparisons used 320 groups, consisting of 312 warm worker runs and eight startup groups with nine launches for each of four methods. The other 88 groups included a longer build-free requirement. Warm results use three fresh processes, five shuffled rounds per method per process, then the median of process medians. The [timing file](../lab/climb/results/timings.csv) includes the fastest and slowest process medians. A small difference on one CPU may reverse on another.

- The [monitor](../lab/climb/quiet.py) sampled all 18 logical CPUs and checked for compilers, build tools and other Tocolo or Lexcount workers. It required at least three seconds at or below 15% total utilization before starting. During a trial it subtracted only observed CPU time of the local benchmark process across successive samples, allowing up to 18% background utilization. An overlap, missing coverage or a gap above 0.6 s invalidated the whole trial. The observer did not change any other job.
- [Rechecking the trace](../lab/climb/timings.py) found **zero observed overlapping compilers or other Tocolo tests** in accepted groups. Median trial-average background load was 4.22%, peak estimated background 17.95%, maximum observation gap 0.326 s. Total machine load including the benchmark's own parallel work reached 79.35%. Activity shorter than the sampling interval can be missed.
- The 320 groups followed 86 discarded attempts, plus seven discards in an abandoned startup pilot. We restarted the startup comparison with short pauses outside the timed region. No discarded timing entered a median.
- During the [third test campaign](../lab/climb/results/short_campaign.json) the observer saw builds or tests at 7,060 of 10,008 observations. On 2,812 of those observations CPU use was at least 90%. It reached 100% at times. The guard waited through the busy intervals. No external job was paused, stopped, or reprioritized.
- A [post-hoc check](../lab/climb/results/short_sensitivity.csv) retained 27 of 48 short-study processes after requiring 30 preceding seconds without compilers or tests. All 13 combinations with data stayed on the same side of the 10× threshold. Imposing a 15% peak background limit across that entire 30-second period and the run left just one process, too few to draw conclusions.
- To cover all 16 cases, a [separate two-method repeat](../lab/climb/results/clear.csv) required 30 preceding seconds with no observed compilers or other Tocolo tests, in addition to the original load limits. Every case stayed on the same side of 10×, including the near miss on Gemma 4 short prompts. Mixed GPT-5.5 went from 11.54× to 11.99×. One fresh process per combination and five rounds make this a check on the conclusion. It does not replace the original three-process measurements. The [24 individual-call runs](../lab/climb/results/isolated_monitor.csv) also passed this longer build-free check.
- Another [48 processes](../lab/climb/results/passes_monitor.csv) measured first and subsequent passes with the same 30-second rule. These 88 additional groups had two discarded attempts. None of the 408 accepted groups included an observed compiler or other Tocolo test.
- The host was an Apple M5 Max running macOS 27.2.1, with Rust 1.100.1 for `aarch64-apple-darwin`. [The build script](../lab/climb/build.py) verifies a separate export of Tocolo 2.1.0 at `727ecc034567bf57aceb989735b300f9329d9856`. These comparisons use the parallel and SIMD features, local exact tokenizer data, and `exact_text: true`. Results apply to this snapshot.
- [The energy reader](../lab/energy_meter.c) obtains the macOS process energy estimate (`ri_energy_nj`) across worker threads. One µJ per call is one joule per million calls. This is an operating system estimate of task energy. It excludes other devices, idle attribution, remote inference and whole-system power. Values near loop overhead are especially uncertain.

[Trial-level load and binary hashes](../lab/climb/results/monitor.csv) · [Load summary](../lab/climb/results/load.json) · [Aggregate verification](../lab/climb/audit.py) · [Local replay instructions](../lab/climb/README.md)
