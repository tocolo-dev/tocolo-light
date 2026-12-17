# Choosing a counter

Use the [V2 Rust API](v2.md) to build against the tracked crate today.
To try the newest work, run the [two-mode research preview](preview.md).
The preview is a separate Rust crate assembled in the ignored build
directory. It includes a CLI, an append-only session, reusable prompt
fragments and optional media metadata. Existing callers and language
packages keep their previous behavior.

| Goal | Start here | Why |
| --- | --- | --- |
| Estimate a whole prompt | Preview Balanced | Lowest weighted error of our two preview modes |
| Count often on a tight CPU budget | Preview Fast | Fewer table lookups and a smaller sample |
| Update a growing UTF-8 string | Preview session | Only the new suffix and an open boundary need work |
| Reuse a long template with a changing question | [Preview composer](splice.md) | A one-time scan prepares the stable pieces for reuse |
| Score the same text for multiple families | [Transposed tables](columns.md) | Share the address calculations and fingerprint checks across families |
| Check a hard context limit | Exact tokenizer for the actual request | Any heuristic can miss, especially near a cutoff |
| Include attachments | [Supported media profiles](media-lab.md) | Image dimensions, audio frames or video metadata have different counting rules |
| Use a published-style language interface | [Existing V1 adapters](bindings.md) | These exercise the integration path while the Rust experiments continue |

## What the numbers mean

For the newest tables, see [math, schemas and emoji](confirm.md) and
[intact long documents](documents.md). Use the [programming, SQL and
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
| What happens on long documents? | [Natural contexts, fixed budgets and early stopping](documents.md) |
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
