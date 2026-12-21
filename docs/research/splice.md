# Reuse both sides of a prompt

Consider a prompt made of fixed instructions, a new question and a saved
block of context. An [append-only session](stream.md) can reuse the
instructions but must process everything that follows the question
again. The [revised Rust preview](preview.md#reuse-fixed-instructions-and-context)
can cache both fixed pieces. The caller owns the summaries. There is
no global cache, key lookup or string concatenation inside the counter.

## What a summary stores

The [implementation](../lab/splice.rs) computes both possible byte
alignments when preparing a fragment. This is necessary because one
added byte on the left switches all pairs on its right. A summary
retains two integer sums, its length, the first and last few bytes,
a flag and value for simple runs, and a reference to the composer.
It does not borrow the input string. **Keep summaries private.** Each
end can contain three original bytes in Fast or five in Balanced.

`join` uses the length of the left piece to pick the alignment of the
right piece. It then adds the local scores that cross the join, at most
three in Fast or five in Balanced. The result can be joined again.
Only the final count adds the document edges and rounds. This makes
the result independent of grouping. Joins reject different composers
or a combined length that overflows `usize`.

`with_insert` knows which alignment to use on the fresh piece and
can skip computing the other one. It handles very short pieces and
inserts above 16 MiB with the general join. It returns just the final
count. A fixed number of boundary operations plus processing the
insert pays for both joins. Preparing a reusable string costs more
than reading it once.

## Does it preserve accuracy?

We recombined previously seen [mixed test](transfer.md) fields into
5,376 synthetic prompts, with 64 alternatives at each fixed end.
Each prompt has a changing middle. The smallest cases use JSON-like
delimiters without intervening spaces. These are literal strings.
The other two sets put the question between excerpts. The reference
tokenizers read the concatenated text.

For every prompt on o200k, Gemma 4, Llama 4 and Qwen 4, both join
orders and the specialized insertion matched an **unsampled Light
scan**. That makes 43,008 mode, prompt and family combinations.
This is an implementation check. The full rule is still an estimate.

| Texts | Mean bytes | Median inserted bytes | Bytes ÷ 4 | One-shot Fast | Reused Fast | One-shot Balanced | Reused Balanced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 snippets | 48 | 27 | 23.08% | 4.82% | 4.82% | 4.36% | 4.36% |
| 1,024 passages | 1,748 | 61 | 16.97% | 2.20% | 2.20% | 1.49% | 1.49% |
| 256 documents | 12,114 | 67.5 | 16.23% | 2.68% | 1.63% | 1.76% | 0.94% |

Errors average per-family total absolute misses divided by reference
tokens. A long one-shot call samples. Cached summaries include every
byte at preparation time. In these longer cases, paying for full
coverage up front also made the answer more accurate.

Adding separately rounded Balanced counts changed the result in
8,794 of 16,384 snippet comparisons, 3,610 of 4,096 passage comparisons
and 914 of 1,024 document comparisons. The largest difference was
28 tokens. Summing happened to give lower weighted error on the
snippets (4.08%) and higher error on the other sets (1.72% and 0.97%).
It cannot preserve the estimate for the same assembled text.

## When is preparation worth paying for?

For the passage workload, both modes recovered preparation costs by
the third use on every family. On longer documents one-shot work is
already capped. Preparation takes more uses to pay back because it
reads the whole document at both alignments.

| Workload | Mode | One shot ns | First use including prep ns | Next use ns | First win on time | First win on CPU energy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Snippets | Fast | 16.6 | 34.9 | 18.1 | None | None |
| Snippets | Balanced | 35.3 | 51.5 | 32.4 | Inconsistent | Varies widely |
| Passages | Fast | 519 | 1,050 | 33.9 | 3 uses | 3 uses |
| Passages | Balanced | 1,027 | 2,160 | 61.7 | 3 uses | 3 uses |
| Documents | Fast | 744 | 6,718 | 35.2 | 10 uses | 11 uses |
| Documents | Balanced | 2,471 | 13,781 | 59.4 | 6 uses | 7 uses |

The first use prepares both ends, then inserts a new middle. Subsequent
uses call `with_insert` with new text. If `B` is the first cost, `I` the
next cost and `S` one-shot cost, we solve `B + (r - 1) I ≤ r S` for
the smallest whole number of requests `r`, per family. The table
summarizes those estimates. They are sensitive to cache locality,
input size and noise. In particular, Qwen 4 had no time gain on the
small snippets and a negligible energy difference.

| Balanced CPU µJ per call | One shot | First use with prep | Next insertion | All three pieces prepared | Regular Tocolo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Snippets | 0.236 | 0.393 | 0.229 | 0.251 | 2.78 |
| Passages | 7.20 | 16.03 | 0.404 | 0.244 | 59.73 |
| Documents | 17.41 | 105.39 | 0.418 | 0.235 | 420.48 |

On the document workload, Balanced with a new middle was **41.6×**
faster and used **1/41.7** as much CPU energy as a one-shot Balanced
call once prepared. Fast was **21.2×** faster and used **1/19.4** as
much. A stored Fast prefix with a new middle and a replayed suffix
took 1,628 ns. It can still be useful when the new text is all at the
end. When all three pieces were already prepared, two general joins
and rounding took 16.6 ns for Fast and 29.7 ns for Balanced.

Medians use the [same measurement protocol](energy.md) on four families.
Ratios are computed within family first. One-shot input strings were
already concatenated. Every cached case assumes direct references to
the summaries. The measurement excludes storage, eviction, looking up
cache keys and retrieving source text. Applications should include
those costs before choosing a caching strategy.

[Aggregate measurements](splice.json) · [Reproduction instructions](../lab/README.md#reusing-both-sides-of-a-prompt)
