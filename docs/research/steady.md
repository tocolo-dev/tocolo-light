# Pricing a proposed edit

When an application knows the edit position, it can reuse almost
all of the work from the initial count. This experiment asks how
well that works on a single-character insertion at the front, in
the middle or at the end of a document.

## What changed on the reserved excerpts?

**The six-byte version missed the size of the change by at most
three tokens across 110,808 single-character insertions.** It also
gave 2.00% weighted error in the total on the 11,664 edited and
original texts. We recommend it for comparing several proposals
against the same text. The initial scan reads the whole string.

These are mean absolute errors in the change, in tokens. The last
column is the single largest absolute error in a change at any of
the three positions. Each position covers 36,936 comparisons.

| Method | Append | Insert at front | Insert in middle | Largest |
| --- | ---: | ---: | ---: | ---: |
| Bytes ÷ 4 | 0.52 | 0.44 | 0.83 | 5 |
| Characters ÷ 4 | 0.60 | 0.63 | 1.04 | 5 |
| Selective | 14.78 | 29.36 | 24.37 | 1,429 |
| Balanced | 11.14 | 19.69 | 16.23 | 1,811 |
| Four-byte grid | 0.41 | 15.29 | 11.27 | 568 |
| One alignment, full six-byte scan | 0.30 | 7.59 | 5.34 | 180 |
| Both alignments, three bytes | 0.29 | 0.31 | 0.62 | 4 |
| Both alignments, four bytes | 0.27 | 0.28 | 0.54 | 4 |
| Both alignments, six bytes | 0.26 | 0.27 | 0.51 | 3 |

**Both changes matter.** Reading the entire text on one alignment
removed most of the append error but still left jumps of up to
180 tokens on front edits. Including the second alignment reduced
mean error on front edits by another 7.32 tokens. The paired 95%
interval for that reduction was 6.80 to 7.89, resampling the 1,318
source rows 2,000 times. Excluding all 17 deliberately selected
cutoffs still gave a worst front-edit error of 180 on one alignment
and three on both.

The six-byte rule missed by more than one token on 2,507 of
110,808 changes. It reported a decrease 1,581 times when the
exact count held steady or rose. No observed maximum guarantees
a bound on future input.

### How close were the totals?

| Method | Weighted error | Worst family average | Within 5% for 20+ tokens |
| --- | ---: | ---: | ---: |
| Bytes ÷ 4 | 19.41% | 29.28% | 12.5% |
| Characters ÷ 4 | 37.71% | 51.18% | 7.5% |
| Selective | 2.61% | 3.56% | 80.7% |
| Balanced | 2.27% | 3.11% | 86.8% |
| Both alignments, three bytes | 3.19% | 4.61% | 72.5% |
| Both alignments, four bytes | 2.75% | 4.08% | 79.9% |
| Both alignments, six bytes | 2.00% | 2.97% | 88.6% |

The six-byte rule still missed an individual count by 38.8% among
texts with at least 20 actual tokens. The largest undercount was
3,772. The absolute error in a change can be small even when a
long prefix is consistently mispriced.

All 221,616 counts from regular Tocolo matched the independent
references. The six versions of each source excerpt are correlated.
We intentionally sampled many lengths at method thresholds. Treat
these results as an edit test, with the ordinary workload results
below for comparison.

## When is preparation worth it?

On medium texts the six-byte rule needed **four proposals against
one base** to use less time and CPU energy than Selective rescanning
each version. With four bytes of context it needed two. A one-off
count has different economics. On everyday text Selective took
192 ns in this run and the unsampled six-byte rule took 702 ns.

All times below are nanoseconds per call. Each row uses the same
texts and substitutions across the methods. The three groups have
128, 48 and 12 base texts with a median of 277, 2,833 and 21,350
bytes respectively, rounded to the nearest byte. We timed the
three insertion positions on every base.

| Operation | Up to 512 B | 513 B to 8 KiB | Over 8 KiB |
| --- | ---: | ---: | ---: |
| Selective on assembled text | 102 | 889 | 1,638 |
| Balanced on assembled text | 185 | 1,552 | 3,445 |
| Four bytes, prepare and edit | 189 | 1,557 | 12,060 |
| Four bytes, prepared text | 11.0 | 9.8 | 10.8 |
| Four bytes, prepared site | 6.9 | 5.9 | 5.7 |
| Six bytes, prepare and edit | 369 | 3,233 | 25,749 |
| Six bytes, prepared text | 20.8 | 18.3 | 19.5 |
| Six bytes, prepared site | 12.2 | 10.4 | 10.7 |
| Regular Tocolo on assembled text | 2,172 | 25,650 | 535,920 |

The next table shows estimated **CPU joules per million calls**.
The same numbers give microjoules per call. The comparison uses
the macOS process energy estimate on one Apple M5 Max. It excludes
the display, the rest of the computer and the cost of a host API.

| Operation | Up to 512 B | 513 B to 8 KiB | Over 8 KiB |
| --- | ---: | ---: | ---: |
| Selective on assembled text | 0.778 | 6.90 | 12.68 |
| Four bytes, prepare and edit | 1.511 | 12.89 | 101.20 |
| Four bytes, prepared text | 0.086 | 0.074 | 0.073 |
| Four bytes, prepared site | 0.056 | 0.046 | 0.044 |
| Six bytes, prepare and edit | 2.753 | 24.82 | 199.25 |
| Six bytes, prepared text | 0.148 | 0.131 | 0.122 |
| Six bytes, prepared site | 0.092 | 0.075 | 0.072 |
| Regular Tocolo on assembled text | 14.09 | 161.18 | 3,448.20 |

For `n` proposals, compare the cost of preparing and making the
first edit plus `n − 1` prepared-text calls to `n` full calls to
Selective. The first win on both metrics was at five, four and
sixteen proposals for the six-byte rule. The four-byte rule
needed three, two and nine. All four timed families agreed on
these thresholds. They are estimates from measured components
and can move with the hardware, edit size and cache state.

To see how much each option costs at four suggestions, run the
following. Change the number or try `live-small` and `live-long`.

```sh
python3 lab/scorecard.py --test live-medium --relative selective --proposals 4
```

### What if the input is only counted once?

Here the new methods scan the entire text at both alignments.
The speed columns give median speed relative to regular Tocolo.
The last column counts families meeting 10× speed and at most
5% weighted error, for everyday and complex input respectively.

| Method | Everyday ns | Speed | Math, API and emoji ns | Speed | On target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selective | 192 | 27.7× | 88.5 | 18.7× | 4/4 and 4/4 |
| Balanced | 333 | 15.8× | 161 | 10.3× | 3/4 and 2/4 |
| Both alignments, three bytes | 185 | 28.7× | 97.4 | 17.0× | 4/4 and 4/4 |
| Both alignments, four bytes | 339 | 15.7× | 160 | 10.4× | 3/4 and 3/4 |
| Both alignments, six bytes | 702 | 7.6× | 342 | 4.9× | 0/4 and 0/4 |

These timings use warm, borrowed Rust inputs on one core, with
o200k, Gemma 4, Llama 4 and Qwen 4. We took the median of five
rounds targeting 100 ms per method, then the median across three
processes per family, then across families. The second Gemma 4
process on complex text was substantially slower than the other
two. All three are included in the median. The [raw timing
summaries](steady.json) include each process. Use the [larger
comparison](policies.md) for Fast, Balanced and Selective across
all 19 families.

## Accuracy on earlier texts

Each cell gives the mean of 19 families' weighted absolute errors.
The full scan in the second column of results uses a single
alignment with all of Balanced's corrections. The final three
columns use both alignments. They read every byte for the initial
estimate.

| Validation set | Balanced | Full scan | Three bytes | Four bytes | Six bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Everyday | 1.91% | 1.83% | 3.18% | 2.27% | 1.73% |
| Code, SQL and translations | 2.62% | 2.60% | 3.42% | 2.76% | 2.40% |
| Math, API text and emoji | 2.87% | 2.84% | 3.10% | 2.86% | 2.76% |
| Short commands and formatting | 2.82% | 2.82% | 4.45% | 3.24% | 2.46% |
| Intact documents | 2.52% | 2.00% | 3.00% | 2.69% | 1.99% |
| Long Chinese | 2.15% | 1.86% | 3.36% | 3.00% | 1.84% |
| Chinese with separators | 6.65% | 6.65% | 10.90% | 8.10% | 6.22% |

On intact documents most of the gain came from reading the whole
text. Adding the second alignment changed the error by only
0.002 percentage points. The second alignment helped more on
short commands. On the everyday set 87.6% of six-byte estimates
with at least 20 actual tokens were within 5%. The worst error
in that group was 60%.

The [three-byte table](quad.md) needs its own fitted prices. Removing
both correction terms from the other tables gave 11.70% error on
everyday inputs. The separately trained three-byte table brought
that down to 3.18%. Both were already available. We retained the
uncorrected version as a control before opening the edit results.

### What about repeated digits and structured text?

A draft keeps its score local. It skips the [special rule for digits](numbers.md)
that can affect a whole input. We replayed the earlier numeric and
[structured tests](structure.md) with the same calibrated tables
as the draft preview. All 35,131 regular counts matched the saved
independent references. These figures measure total error on the
original synthetic texts. They do not measure the effect of an edit.

| Validation set | Texts | Selective | Four bytes | Six bytes | Worst family, six bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Numeric inputs | 1,129 | 0.25% | 1.03% | 1.01% | 3.13% |
| Repeating digit cycles | 152 | 0.38% | 2.77% | 2.87% | 6.00% |
| One digit repeated | 220 | 0.006% | 0.97% | 0.505% | 0.94% |
| Structured inputs | 720 | 1.69% | 1.57% | 1.57% | 2.53% |
| Mixed-case identifiers | 48 | 3.42% | 3.55% | 3.56% | 7.94% |
| Floating-point arrays | 48 | 3.19% | 3.04% | 3.07% | 6.68% |

Averaged over each full set, both draft widths met 5% weighted
error for all families. The individual categories are subsets.
On digit cycles the six-byte estimate missed a single total by
608 tokens and three families exceeded 5% weighted error. For
known numeric input, prefer a one-shot rule with the digit check.
See [all categories](steady-stress.json) and the
[verification script](../lab/steady_stress.py).

## Why a single insertion matters

Our usual [score](boundaries.md) predicts two token starts at once.
In `abcdef` it looks at the pairs `ab`, `cd` and `ef`. Adding `!`
at the beginning changes the pairs to `!a`, `bc`, `de` and `f`.
Every pair changed even though the last six bytes are identical.
[Anchoring the samples](grid.md) helps when text grows at the end.
An edit at the front can still shift almost every lookup.

The [earlier overlap experiment](languages.md) used both possible
alignments up to a length limit. The [training code](../lab/language_fit.py)
already fits both. For an input with 40 tokens, the sum on even starts
targets 40 and the sum on odd starts targets 39. The latter misses
the start at byte zero. That lets us average the two estimates
without a second set of parameters.

The new [Rust implementation](../lab/steady.rs) visits every byte,
includes the true neighbors and rounds just once. It supports three
context widths. Three uses the direct table, four adds the hashed
correction, and six also uses the longer correction when a fingerprint
matches. The unit of each lookup is 1/64 of a token. For a nonempty
string, add 64 to the combined sum to restore the first start, add
another 64 for rounding, then divide by 128 and round down. Bound
the answer to the range from one to the UTF-8 byte length. An empty
string always gets zero.

## What changes during an edit?

1. **Prepare the original.** A [draft](../lab/steady.rs) borrows
   the immutable UTF-8 text and tables. It stores the unrounded sum.
2. **Pick a byte range.** Reject invalid endpoints or a reversed
   range. Subtract the scores of windows that touch the removed
   text or span the join. Inserting into an empty range can still
   change the windows that cross it.
3. **Estimate a replacement.** Add the scores inside the insertion
   and across its joins, then round. For short inserts some windows
   span both joins. The implementation packs the two edges and the
   insertion into one integer and counts each window once.

For a width `W`, deleting `d` bytes and inserting `a` bytes needs
at most `d + a + 2(W − 1)` local scores once prepared. Replacing
nothing with a single ASCII character at width six takes at most
eleven lookups of the local score. Each score can use three tables.
This bound holds at any document length. A fixed site stores up to
five bytes from each neighbor and the sum with the old windows
removed. Trying a new one-byte insertion there takes at most six
local scores. Treat the retained context as private text.

One proposal leaves the base unchanged. The caller can compare
many alternatives against that same base. Committing a change
invalidates the old preparation for subsequent edits to the new
text. Use the [streaming API](stream.md) for a series of appends
or the [fragment composer](splice.md) for several reusable pieces.

## Try it in Rust

From the prepared checkout on the test Mac, try the command below.
It replaces `blue` with `clear`. The offsets are UTF-8 bytes, with an
exclusive end. Add `--fast` before the numbers to try the four-byte
version. Each CLI call starts a process and prepares a new base.
Keep private replacements out of command-line arguments.

```sh
printf '%s' 'A blue sky' | dist/research/draft/bin/light-edit-o200k 2 6 clear
```

For repeated suggestions, [prepare a local Rust package](../lab/POLICY.md#build-the-draft-examples)
and use it as a path dependency. The [extension](../lab/draft_api.rs)
uses the same per-family tables as the [Selective archive](selective.md).
It leaves the existing release and the archives unchanged.

```rust
use tocolo_light_preview::{Estimator, FAMILY};

fn main() {
    let counter = Estimator::new(FAMILY).unwrap();
    let base = counter.draft("A blue sky");
    let slot = base.slot(2..6).unwrap();
    for color in ["clear", "grey", "bright blue"] {
        let tokens = slot.tokens(color).unwrap();
        println!("{color} gives {tokens} tokens");
        assert_eq!(base.preview(2..6, color), Some(tokens));
    }
    assert_eq!(
        slot.tokens("clear"),
        Some(counter.estimate_steady("A clear sky").tokens)
    );
}
```

Use `draft_fast` with `estimate_steady_fast` for the four-byte
variant. A proposal returns the new **total**. The signed change is
that total minus `base.tokens()`. Invalid ranges return `None`.
Neither version allocates a new string for a proposal.

## How we checked the result

The [worker](../lab/steady_bench.rs) compares insertions,
deletions and replacements with fresh scans of the assembled text.
An [independent Python calculation](../lab/steady_report.py)
sums the even and odd positions separately and checks the result
on every string. Equality with that calculation verifies the
implementation. Accuracy uses an independent tokenizer.

The [separate Rust consumer](../lab/draft_consumer.rs) compares
the local examples to the frozen results. Each pass checks
1,108,080 totals across Fast, Balanced, Selective and the two
draft widths. A further 886,464 proposals exercise insertions,
cached sites, replacement, deletion and reversal. The
[build receipt](draft-check.json) identifies the exact sources
and the binaries used for these checks.

The edited texts and reference counts are the same as in the
[sampling study](grid.md#how-the-comparison-works). A seeded
subset supplies timing on bases up to 512 bytes, from 513 bytes
through 8 KiB and above 8 KiB. Each selected base contributes all
three insertion positions. Absolute error in the update compares
the change in the estimate to the true change at that position.

The benchmark excludes constructing the strings and finding the
edit, and includes the Rust boundary checks on the preview path.
Knowing the old and new strings alone would still require finding
the changed range. The raw sum deliberately has no whole-input
run detection or sample cap. Both would let a local change alter
the cost of remote text. Long repeated patterns deserve separate
checks. These experiments leave all packaged APIs unchanged.

[Aggregate results](steady.json) · [Reproduction](../lab/POLICY.md#check-proposed-edits)
