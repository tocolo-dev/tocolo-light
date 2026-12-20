# Does mixed language training recover the lost accuracy?

## Development comparison

Treat [all six previous panels](results/language_screen.csv) and the
three older collections as development data now. Use their counts for
comparison only. Add longer text made from the original training splits.
Join examples in their original order within source and language, using
one newline between them. Make a new document once approximately
1.5 KiB are available. Keep any remaining text over 512 bytes. Recount
each resulting text with its separators using the reference encoder.
This takes 183,222 examples from 249 source and language groups to
17,814 inputs and 29,188,935 bytes. No new data enters the serving loop.

Keep the [same solver and penalties](ADAPT.md). On original general
examples try the original targets (`exact`) and the previous floored
targets (`guard`). Fit the added and coding examples to true counts
in both cases. The scores are still approximations in both cases.
Across 16 fits, prefer one that preserves a growth WAPE below 1.5%,
improves all three pooled transfer figures over the original scores,
keeps the worst profile and panel below 5% and minimizes growth WAPE
among those fits. All numbers below use one of the two Qwen references.

| Table | New tokens | Sampled final | FLORES | WiLI | LongBench |
|---|---:|---:|---:|---:|---:|
| Original | 2.919% | 2.328% | 4.016% | 3.030% | 3.838% |
| Previous tool fit | 1.308% | 1.335% | 4.529% | 3.561% | 4.152% |
| exact-all-1 | 1.272% | 1.325% | 3.759% | 2.917% | 3.884% |
| **exact-all-4** | **1.338%** | **1.339%** | **3.795%** | **2.875%** | **3.833%** |
| exact-all-16 | 1.442% | 1.358% | 3.862% | 2.876% | 3.803% |

Select `exact-all-4` for the next evaluation. The last decimal in the
LongBench comparison is too small to attach practical importance to.
On additions, original scores gave 54 undercounts above 10%, including
11 exceeding 511 tokens. The previous fit and the selected one have
eight, including four above 511 tokens. On WiLI, the selected table
reduces the number above 10% from 3,778 to 2,159. It has two severe
misses compared to one for the original. This decision retains some
risks and is intended for prospective testing.

## Before looking at new counts

Freeze [input and pack hashes](language_cases.json). Take the first
128 eligible final-shard issues in hash order using `Light-language/`.
Require at least 65,536 bytes before the final 16 additions. Exclude
all 768 prior test issue IDs, all 1,166 training issue IDs and duplicate
final texts. Count exact duplicate training messages separately.
Selection uses no token counts or estimator output.

Use two renderings of these same 128 issues. The first is the original
compact JSON. The second writes string message bodies on the following
line, including literal newlines and quotes. It keeps compact JSON for
other fields and structured content. It can have shorter histories.
Treat it as a test of serialization sensitivity. Both representations
are raw text and neither is a vendor chat template. Keep each issue
together in the 10,000 paired resamples. Do not count these renderings
as independent observations.

Retain the original and previous tool fits. Use full Tocolo recounts
and streaming, its sampled method, Tokenizers 1.0 with checked IDs, the
earlier Light stream, and byte and character heuristics as controls.
Verify the estimated prefix, exact prefix and unseeded variants of the
new table using independent arithmetic. Check fraction carry and the
effect of splitting each update into 64 writes. Test an additional
2 KiB budget for single messages and first-pass estimates. Include
4 KiB as a speed and accuracy diagnostic.

Require a reduction of at least 25% in pooled new-token WAPE versus the
original table and a paired 95% interval excluding zero, on each rendering.
Allow at most 0.25 percentage points more WAPE than the previous fitted
table. For first-pass totals require pooled error no worse than the
original, within 0.25 points of the previous fit and under 5% on each
profile. For additions require fewer than 1% under by over 10%. Show
each result and large misses even if a gate fails. Keep energy and
latency results separate from accuracy. Reuse identical Rust scoring
code and keep experimental weights out of the shipped package.

Also check older [TyDi QA](https://huggingface.co/datasets/google-research-datasets/tydiqa),
dialogue and Rust source corpora plus [XQuAD](https://github.com/google-deepmind/xquad)
passages. These have not been compared in this screen, but are
historical evaluation data from Light. Keep unique texts over 512 bytes.
Exclude byte-identical examples from all calibration splits, joined
examples, tool calibration and the three transfer collections. This
cannot exclude partial overlap or translated passages. Check archived
references against current independent encoders and regular Tocolo.
Use the same five profiles, reporting the four distinct references
for pooled results. Require no increase above 0.25 points in any
pooled domain versus original, and WAPE below 5% on each profile
and domain, before recommending any broader use.
