# Choosing a counter

Use the [V2 Rust API](v2.md) to build against the tracked crate today.
To try the newest work, use the [Selective build](selective.md) or
the [two-mode research preview](preview.md).
The preview is a separate Rust crate assembled in the ignored build
directory. It includes a CLI, an append-only session, reusable prompt
fragments and optional media metadata. Existing callers and language
packages keep their previous behavior.

For a comparison of **Direct, Fast, Selective and Balanced**, see
[the single-family builds](small.md). It covers code size, shared
tables, package downloads and the case for one public default.

| Goal | Start here | Why |
| --- | --- | --- |
| Estimate a whole prompt | Preview Balanced | Lowest weighted error of our two preview modes |
| Count often on a tight CPU budget | Preview Fast | Fewer table lookups and a smaller sample |
| Aim for 10× speed with under 5% weighted error | [Optional Selective build](selective.md) | Both targets met in all 19 families on the two new tests |
| Update a growing UTF-8 string | Preview session | Only the new suffix and an open boundary need work |
| Compare edits to the same text | [Private Rust draft](steady.md#try-it-in-rust) | Reuse a full initial count and update only the affected windows |
| Reuse a long template with a changing question | [Preview composer](splice.md) | A one-time scan prepares the stable pieces for reuse |
| Score the same text for multiple families | [Transposed tables](columns.md) | Share the address calculations and fingerprint checks across families |
| Check a hard context limit | Exact tokenizer for the actual request | Any heuristic can miss, especially near a cutoff |
| Compare errors around a size threshold | [Token budget replay](budgets.md) | See which estimates would accept oversized requests or reject good ones |
| Include attachments | [Supported media profiles](media-lab.md) | Image dimensions, audio frames or video metadata have different counting rules |
| Use a published-style language interface | [Existing V1 adapters](bindings.md) | These exercise the integration path while the Rust experiments continue |

## Read the measurements

The [scorecard](../lab/scorecard.py) reads the saved Rust results
without network access, dependencies or the original inputs.
Choose one workload and one baseline. In both cost columns, 100%
means the cost of the baseline and 10% means one tenth of it.

```sh
python3 lab/scorecard.py
python3 lab/scorecard.py --test short --family o200k
python3 lab/scorecard.py --test documents --relative sampled --hardware
python3 lab/scorecard.py --test chinese --family qwen4
python3 lab/scorecard.py --test everyday --pareto
python3 lab/scorecard.py --test suffix --relative direct --all-methods
python3 lab/scorecard.py --test commands-zh --relative selective
python3 lab/scorecard.py --test density-documents --relative narrow
python3 lab/scorecard.py --test requests-ja --relative selective
python3 lab/scorecard.py --test directives-ko --relative lexicon
python3 lab/scorecard.py --test lexicon-separators --relative separated
python3 lab/scorecard.py --test hangul --relative separated
python3 lab/scorecard.py --test grid-documents --relative selective
python3 lab/scorecard.py --test live-medium --relative steady
python3 lab/scorecard.py --test live-medium --relative selective --proposals 4
python3 lab/scorecard.py --caller python --relative characters
python3 lab/scorecard.py --caller node --relative tokenx
python3 lab/scorecard.py --caller go --test documents --relative tokenestimate
```

Rows run from fastest to slowest. The **On target** column counts
how many families met both criteria
on the same workload, at most 5% weighted error and at least 10×
speed relative to regular Tocolo. Use `--pareto` to keep only the
tradeoffs. A row disappears if another selected row is at least as
good on error, time and CPU energy and better on one or more.
The comparison uses the reported averages and medians. Tiny
differences can be noise and a win can depend on the mix of families.

For edits, use `--proposals 4` to spread one initial scan over four
suggestions for the same base text. This models the cost per suggestion
using the measured first and subsequent edits. The three live tests
show the measurements separately when run without this option.
Their Pareto view includes setup and defaults to one proposal.

Use `--all-methods` for the controls in an experiment. The
[application comparisons](clients.md) use Python, Node and Go on
`complex` and `documents`. Go has native Rust Light controls in these
results. The output identifies all cross-language comparisons.

## Try a workload in the prepared checkout

The [local comparison](../lab/workload.py) checks a series of texts
against the pinned tokenizer. Pass one JSON string per line. The
language model never receives the strings. The Rust worker processes
one at a time in memory and returns only aggregate errors.

```sh
printf '%s\n' '"Please send the agenda."' '"SELECT 1"' | python3 lab/workload.py
python3 lab/workload.py --family qwen4 --json < my-texts.jsonl
```

Use separate lines for separate requests. Escape embedded newlines
as `\n` inside a JSON string. Blank lines and JSON objects are
invalid. Empty strings are allowed. Short inputs have fewer than
20 actual tokens. The comparison includes the number of longer inputs
undercounted by over 10%. Such misses can matter more than the
average if the application rejects oversized requests.

This evaluates raw text. It leaves message templates, surrounding
tools and attachment tokens to the caller. It needs a prepared
[research worker and reference assets](../lab/POLICY.md). The
standalone [preview archives](preview.md) include their own Light
estimator and never require those reference assets.

## What the numbers mean

For the latest candidate, see [everyday inputs and long Chinese text](policies.md),
[math, schemas and emoji](confirm.md) and [intact long documents](documents.md).
Use the [programming, SQL and
translation test](field.md) for revised Fast and Balanced on short inputs
and [the mixed test](transfer.md) for the original preview on longer,
more varied text. These two earlier reports include
regular and sampled Tocolo, other libraries and repeated measurements
across 19 families. On 128k-token contexts the older V2 Balanced
remains competitive.

* Weighted error answers how many tokens we missed across a workload,
  adding up the magnitude of each miss. Positive and negative errors
  cannot cancel.
* The share within 5% answers how often an individual estimate was
  close. Below 20 tokens one token already exceeds 5%, so we separately
  report the share within one token.
* Time per call and CPU joules per million calls describe the same
  workload. Small values are good. A 10× speedup means a call takes
  one tenth as long as the comparison.
* A locally verified tokenizer, a count from another estimator, and a
  recorded API total answer different questions. See [route adaptation](routes.md)
  and [recorded requests](recorded.md) for the distinction.

## Experiment index

Each study links to an aggregate report and the [lab procedures](../lab/README.md).
Results depend on the mix of text, model choices, software build and machine.
Only compare rows within the same test. Once a set guides a change, it becomes
validation data for later experiments.

| Question | Studies |
| --- | --- |
| Why does a fixed divisor struggle? | [Same-length inputs and the best possible length rule](world.md#can-we-beat-dividing-by-four-without-touching-the-contents) |
| How does the first Rust design work? | [V1 accuracy](accuracy.md), [V2](v2.md), [CPU and energy](energy.md) |
| How can a table replace tokenization? | [Learning starts](boundaries.md), [three-byte stride and sharing](stride.md), [six-byte corrections](six.md), [packing two answers](fold.md) |
| How well does it generalize across models and languages? | [19 tokenizer families](panel.md), [FLORES](languages.md), [WiLI](world.md), [frozen preview](transfer.md) |
| What about short, code-like and structured inputs? | [Applications and other libraries](four.md), [greedy dictionaries](pieces.md), [commands and formatting](commands.md), [technical text](practical.md), [SQL and titles](queries.md) |
| How did the revision improve? | [Windowed dictionary](windows.md), [training and lookup pilot](stencil.md), [independent comparison](field.md), [joint fits and faster lookups](lean.md) |
| What still breaks on complex text? | [Structured stress test](structure.md), [repeated and mixed digits](numbers.md), [math, API descriptions and emoji](confirm.md) |
| Can we make the short scans cheaper? | [Direct, three-byte stride and two four-byte designs](quad.md), [one lookup with two neighbors](projection.md), [wider tables and memory layouts](suffix.md) |
| When does it help to choose a different method? | [Fresh tests of length and script choices](policies.md) |
| How much would it cost to keep several methods? | [Standalone Rust code, package sizes and shared tables](small.md) |
| What happens on long documents? | [Natural contexts, fixed budgets and early stopping](documents.md), [different sampling rates for corrections](multirate.md) |
| How long can a single estimate take? | [Median, 95th and 99th percentiles on shuffled requests](latency.md) |
| Will an approximate check choose the right model size? | [Decisions with and without an exact count near the limit](budgets.md) |
| What about Chinese and Japanese inputs? | [Character and pair estimates](han.md), [checking repeated separators](guard.md) |
| How much can short phrases save? | [Estimates for two to four characters](phrases.md) |
| Does the phrase method also work with kana? | [Short Japanese and Chinese text](kana.md) |
| Are there useful matches beyond four characters? | [Longer phrases in Japanese, Chinese and Korean](lexicon.md) |
| Can the Korean scorer keep word spaces cheaply? | [Handling spaces and ASCII text in Hangul](hangul.md) |
| Does the estimate jump after one edit? | [Fixed sample positions and retaining the prefix](grid.md) |
| How much work does an edit require? | [Reusing a draft for edits at any position](steady.md) |
| Can a tiny SIMD pass reduce sampling error? | [Wide and narrow samples](density.md) |
| Where does the time go in real software? | [Thread pools](pools.md), [packaging](distribution-lab.md), [Python and Node](bridge.md), [Go and Kimi](kimi.md), [Wasm input staging](staged.md), [incremental counting](stream.md) |
| What work can be shared? | [Prompt fragments](splice.md), [multiple tokenizer families](columns.md), [correction layouts](rows.md) |

## Packaging direction

Keep the project independent through the experiments. Use Rust for
one implementation and a shared set of test vectors. Keep language
interfaces thin. A small surface with Fast and Balanced, plus a way
to reuse state for appends, covers the main use cases. Delay stabilizing
parameter formats and adding bindings for a new implementation until
the accuracy and speed tradeoffs settle.

A per-family build lets a consumer take only the tables it needs.
A multi-family application can [group ready requests](columns.md)
or use a shared scan for model comparisons. The revised preview has
21 MiB of text parameters per family. Fast and Balanced share the
first 17 MiB. This tradeoff is
reasonable for a local service with a few active families. Bundling
all tables into every browser or mobile package would be expensive.
A compiled Rust binding is most attractive on the server. For browser
strings, most of the work can be encoding or validation. A host-side
window sampler deserves a separate compatibility contract.

A future Tocolo integration could resolve a model once and make Light
an optional preflight check. Keep the exact path available and report
whether a result is an estimate, what it counted and whether it sampled.
No published package or existing Tocolo checkout is required for an
assembled preview.
