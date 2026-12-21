# How Tocolo Light estimates a count

This page covers the v1 estimator used by the bindings. The [opt-in v2
Rust scorer](v2.md) uses raw byte pairs and four-byte context corrections.

Tocolo Light learns small numerical rules from the counts produced by
Tocolo. At runtime, it resolves a profile, reads a bounded amount of text or
the entire input, adds integer costs and rounds once. It never performs
token merges or constructs a vocabulary. Every method returns an estimate.

## Routing and scope

The [catalog](models.md) is a sorted list of complete, case-insensitive ASCII
names. Identical artifact digests share a family. Profiles for selected
neighboring checkpoints are shared after an empirical comparison on
development inputs. Unknown, unlisted or misspelled IDs fail. Exactness of a
local calibration reference is a property of that reference alone.

Input types are handled by their content. There is no format detector, parser
or language model on the counting path. A line of JSON has many punctuation
and digit transitions. A source file has case changes, repeated indentation
and identifiers. Connected prose has different letter pairs and spaces.
A document with all three contributes all three kinds of transitions.
Binary data, media and message envelopes have no implicit interpretation.

## Cost of a text

The scanner in [src/scan.rs](../src/scan.rs) maps events to integer IDs.

1. The first scalar, the last byte's class and short, regularly spaced
   phrases have boundary features. The phrase check stops at 32 bytes.
2. ASCII transitions distinguish case, digits, whitespace, quotes, separators,
   brackets and other punctuation. Lowercase letter pairs share 36 initial
   groups. Each upper-to-lower or upper-to-upper pattern uses 12. A word-sized
   bit test adds one signal for long lowercase runs.
3. Digit runs use family rates. After two identical ASCII bytes, repeats have
   a separate rate. Entirely numeric inputs and uniform ASCII runs have a
   shortcut based on a 768-byte calibration probe. On long sampled inputs,
   a shortcut can fire when exceptions are outside the sample.
4. Unicode scalars have script and transition features. A two-bit difficulty
   tier distinguishes more and less frequently split Han, Hangul and
   pictographic scalars. The 8,553-byte tier map covers 34,212 scalars.
5. Frequent ASCII pairs and common non-ASCII characters below U+3000 have
   regularized residual corrections. Unseen cases retain the group cost.
   [build.rs](../build.rs) combines the base rules and offsets into direct
   lookups. A correction adds no extra per-pair lookup during scoring.

The fit uses robustly reweighted, bounded ridge regression on 528 base features
per family. The regularized residual fit then uses only directly observed
events. The deployed scores are signed integer units of 1/4,096 token. No
floating-point math or random state is needed in the library. Nonempty
estimates are clamped to one through the UTF-8 byte length as a sanity check.
This range is not a bound on a tokenizer's true answer. Empty input yields zero.

## Work budgets

All modes read an empty input as zero. At or below the selected budget,
the normal full scorer runs, including in `tiny`. The core borrows a valid
UTF-8 string with known byte length. Space for counting is constant per call.

- **Balanced** scores up to 1,024 bytes, **fast** up to 256. The first scalar
  and end features are charged once. The remainder is split into 16 or eight
  nearly equal strata. Each uses a different deterministic offset to reduce
  alignment with repeated columns. Window edges move inward to UTF-8
  boundaries. Up to two preceding bytes help score transitions. The interior
  score is multiplied by remaining bytes divided by actual scored interior
  bytes. Boundary costs are added separately. UTF-8 alignment can reduce
  the reported payload below the cap.
- **Full** applies the same event rules throughout the input. This removes
  sampling variability but still has estimation error.
- **Tiny** uses a separately fitted token-density table above 32 bytes. Four
  nonoverlapping eight-byte windows contribute seven overlapping byte pairs
  each. Pairs are raw byte values and may include partial UTF-8 characters.
  Positions and the density fit use the same fixed offsets. Each 16-bit pair
  selects one scaled contribution from a 64 KiB family row. Multiply the sum
  by input bytes, add a family intercept, then round. The fit learns from
  the noisy 28-pair observation directly.

`sampled_bytes` measures scored payload. Boundary reads and context bytes
are excluded. Deterministic positions keep results repeatable. They can
miss a dense region or line up with a repeated pattern. Two very similar
long inputs can select different windows. Estimates need not be monotone
when text is appended, and summing many small chunks changes boundary costs.

## Where time goes

Rust uses O(min(n, budget)) work in bounded modes and O(n) in full mode.
Those bounds cover the scoring step. Native adapters that accept arbitrary
bytes validate the entire buffer. The CLI reads the whole input. Converting
a UTF-16 string or copying bytes into WebAssembly also takes linear work.
CPython can reuse an immutable string's UTF-8 representation. Node reads its
local Wasm image on first use. See [measured times](benchmarks.md).

There is a deliberate memory tradeoff. Compact source parameters expand at
build time to about 1.51 MB of normal rates and 1.70 MB of tiny densities
across all 26 profiles. A count looks up one profile. Larger direct tables
avoid runtime reconstruction and improve the hot path. The core performs
no heap allocation, caching of user text or file access.

## Integration boundary

The starting commit is `aeb5862095ad4af98f802563f786329bfdb76568`. Its
private calibration export is isolated under `target/`. Light has no runtime
link to Tocolo. A possible future integration can use the independent Rust
crate behind an explicit estimate option and preserve `quality`, `method`,
`mode` and `sampled_bytes`. Exact requests should continue to require an
exact tokenizer. Pricing, truncation, tokenizer special cases, provider
framing and model limits belong to a caller that knows those rules.
