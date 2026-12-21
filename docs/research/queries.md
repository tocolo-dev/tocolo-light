# Can we teach the estimator syntax without making it slower?

**Yes for queries. Short titles need a different fix.** Relearning
only the last 4 MiB of Balanced on a corpus with generated SQL cut
weighted error on a new syntax and science test from 5.28% to 4.58%.
For scientific titles that same change made almost no difference.
Recognizing learned token fragments on short texts did help.

These results concern experimental alternatives to the [preview](preview.md).
We kept all the original methods and parameters.

## What changed

The [technical test](practical.md) made two weak spots visible. We wrote
a [generator](../lab/query_inputs.py) for SELECT statements, varying
names, casing, quoting, whitespace, joins and expressions. It added 23,832
distinct examples to the 785,258 training texts. The reference tokenizer
supplied the counts and boundaries offline. No database was involved.

* **Residual only** keeps Fast and learns a new six-byte correction on all
  809,090 texts. This has the same lookup cost as [Balanced](six.md).
* **Refit** also relearns the underlying Fast rates. It changes both
  modes. This lets us see whether SQL needs a new base table.
* **Dictionary** matches the longest observed fragment, then starts
  again at the next unmatched byte. It uses the [forward trie](pieces.md)
  trained on the same data. Mistral Legacy uses Balanced because its
  normalized pieces were unsuitable for this byte alignment.
* **Through 160** uses that dictionary up to 160 UTF-8 bytes and the
  refitted Balanced above that. A separate version skips the dictionary
  for strings beginning with SELECT, WITH, CREATE or INSERT followed by
  whitespace. That exception hurt overall, increasing error to 3.67%.

We froze the parameters, code, methods, source checksums and comparison
plan before scoring. After removing repeats and overlaps the test had
50,481 texts. All 959,139 regular Tocolo raw counts agreed with either
tiktoken or Hugging Face Tokenizers, as appropriate to each of the
[19 families](panel.md). Results exclude framing and special tokens.
Each family contributes equally to mean weighted error. Within each
family we divide the sum of absolute misses by total reference tokens.

## New data

| Method | Weighted error | Worst family | Families ≤5% | Within one token below 20 | Within 5% from 20 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| UTF-8 bytes ÷ 4 | 26.50% | 28.98% | 0 | 11.7% | 15.4% |
| Characters ÷ 4 | 26.47% | 28.95% | 0 | 11.8% | 15.4% |
| Preview Fast | 6.55% | 7.25% | 0 | 73.2% | 51.7% |
| Preview Balanced | 5.28% | 6.01% | 7 | 79.2% | 60.7% |
| Residual only | 4.58% | 5.11% | 15 | 81.3% | 68.0% |
| Refit Fast | 5.75% | 6.38% | 1 | 76.1% | 59.5% |
| Refit Balanced | 4.74% | 5.19% | 15 | 81.4% | 67.0% |
| Previous dictionary | 3.79% | 5.13% | 18 | 91.9% | 69.2% |
| Dictionary | 2.94% | 4.34% | 19 | 93.6% | 78.6% |
| Through 160 | 3.55% | 4.34% | 19 | 93.6% | 73.7% |

The last two columns pool eligible text and family pairs. They explain
why the dictionary can be attractive even when another architecture
clears 5% weighted error. Many short items contribute relatively few
tokens to the overall score.

The three sources were [BIRD Mini Dev](https://huggingface.co/datasets/birdsql/bird_mini_dev),
[Gretel synthetic text to SQL](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)
and [SciDocs](https://huggingface.co/datasets/BeIR/scidocs). We used all
eligible scientific titles and a fixed random subset of abstracts. The
[extraction code](../lab/query_test_inputs.py) keeps fields separate.
The weighting reflects these sources and should change for other uses.

| Field | Texts | Bytes ÷ 4 | Preview Balanced | Residual only | Refit Balanced | Through 160 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BIRD questions | 500 | 17.34% | 1.83% | 1.84% | 1.84% | 1.73% |
| BIRD queries | 471 | 18.03% | 8.30% | 3.49% | 3.33% | 3.32% |
| Gretel queries | 5,822 | 13.03% | 10.60% | 5.53% | 5.21% | 4.29% |
| Table definitions and data | 5,558 | 21.95% | 4.69% | 4.89% | 5.65% | 5.56% |
| Query explanations | 5,639 | 23.82% | 3.09% | 2.76% | 2.68% | 2.31% |
| Query prompts | 5,850 | 24.04% | 3.40% | 3.41% | 3.39% | 0.80% |
| Abstracts | 1,000 | 34.23% | 1.89% | 1.89% | 1.89% | 1.89% |
| Titles | 25,641 | 40.25% | 7.54% | 7.55% | 7.55% | 3.40% |

Compared with the preview, refitting Balanced cut BIRD query error by
4.98 percentage points (95% interval 4.61–5.33) and Gretel query error
by 5.40 points (5.22–5.57). On titles the difference was 0.002 points
(−0.010 to 0.015). Adding the dictionary through 160 bytes reduced title
error by 4.15 points (4.08–4.22). We resampled whole source rows 2,000
times within each field and kept the 19 tokenizers and competing methods
paired. These intervals describe variability among rows in those fields.

The principal regression was on table definitions and inserts. Training
on SELECT statements alone can skew shared scores for other SQL. Keeping
the first two lookup tables fixed limited the damage. On the previous
[transfer set](transfer.md) all three Balanced variants rounded to 2.09%
and on [commands](commands.md) they were within 0.01 percentage point.

## Speed and CPU energy

For timings we measured o200k, Gemma 4, Llama 4 and Qwen 4 under the
[same protocol](energy.md). The error column below covers only those
four families on the new test. The other columns show medians across
those families. The speed column uses paired ratios.

| Rust operation | Four-family error | ns per text | CPU µJ per text | Speed vs regular |
| --- | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | 27.21% | ~0.9 | ~0.006 | ~770× |
| Characters ÷ 4 | 27.18% | 15 | 0.099 | 45.5× |
| Preview Fast | 6.09% | 50 | 0.367 | 13.8× |
| Preview Balanced | 4.85% | 92 | 0.694 | 7.4× |
| Residual only | 4.31% | 92 | 0.697 | 7.4× |
| Refit Fast | 5.50% | 49 | 0.365 | 14.0× |
| Refit Balanced | 4.49% | 92 | 0.695 | 7.4× |
| Dictionary | 2.94% | 385 | 2.003 | 1.8× |
| Through 160 | 3.41% | 259 | 1.407 | 2.6× |
| Tocolo regular | 0% | 684 | 4.142 | 1.0× |

For these strings, the 10× speed target allows roughly 68 ns per call.
No method in this round achieved that speed and 5% mean weighted error
on this workload. Even on the previous mixed and command sets, adding
the dictionary through 160 bytes brought median speedups down to 8.7×
and 7.7×. We would keep the smaller change to Balanced as a candidate
and look for faster ways to use more context. All results here now
count as validation for subsequent experiments.

[Aggregate data](queries.json) · [Procedure](../lab/README.md#synthetic-queries-and-unseen-titles) ·
[Fit](../lab/query_fit.py) · [Verification](../lab/query_report.py)
