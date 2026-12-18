# Reproduce the routing and address experiments

Start with the [lab environment](README.md). The private [candidate](../docs/preview.md)
and the [Direct](README.md#direct-stride-and-disjoint-four-byte-estimates),
[Han](README.md#han-character-and-pair-estimates) and
[sampling](README.md#sampling-corrections-at-a-lower-rate) studies provide
the frozen controls. All commands below run from the Light repository
root. The isolated Rust overlays use the pinned Tocolo export. Generated
sources, raw data and per-input measurements stay in `target/`.

The sections group commands by experiment. To recreate the original
order, reserve the inputs and build both frozen workers before
scoring either new set. Run the policy section through the
`validation --check` step, then the neighbor projection and the width study through
its own `validation --check`. Resume with the policy scores followed
by the width scores. Run the single-call experiment last. Keep
training and other CPU-intensive work separate from timing runs.

## Reserve a separate comparison

[policy_inputs.py](policy_inputs.py) draws disjoint source rows from
the [UltraChat and XNLI](README.md#independent-transfer-panel)
and [programming and SQL](README.md#independent-programming-sql-and-translation-test)
files. Stage the five additional files below in
`target/experiments/panels/external/routes/`. The reader checks their hashes
and applies the earlier duplicate and passage exclusions, including the
Chinese and Japanese study. The new files are for evaluation only.

| File | Original |
| --- | --- |
| `drcd.json` | [DRCD development](https://raw.githubusercontent.com/DRCKnowledgeTeam/DRCD/b944790de5af02c5fbb7cd9cb1473d27d169eebf/DRCD_dev.json) |
| `conversation.jsonl` | [CLongEval conversation](https://huggingface.co/datasets/zexuanqiu22/CLongEval/resolve/178d74d88f525f494441f94ef8cff9185a3d3b3a/1-2_long_conversation_memory/small.jsonl) |
| `story.jsonl` | [CLongEval story](https://huggingface.co/datasets/zexuanqiu22/CLongEval/resolve/178d74d88f525f494441f94ef8cff9185a3d3b3a/2-1_long_story_summarization/small.jsonl) |
| `news.jsonl` | [CLongEval news](https://huggingface.co/datasets/zexuanqiu22/CLongEval/resolve/178d74d88f525f494441f94ef8cff9185a3d3b3a/3-1_stacked_news_labeling/small.jsonl) |
| `tables.jsonl` | [CLongEval tables](https://huggingface.co/datasets/zexuanqiu22/CLongEval/resolve/178d74d88f525f494441f94ef8cff9185a3d3b3a/4-2_table_querying/small.jsonl) |

```sh
"$PY_V2" lab/policy_inputs.py
python3 lab/policy_references.py pins --check
python3 lab/policy_references.py references
```

The [checked manifest](policy_inputs.json) pins raw text, source IDs,
exclusions, methods and reference labels. [The independent check](policy_references.py)
repeats the counts using separate tokenizer implementations. It includes
the Kimi splitting rule. Any discrepancy stops the comparison.

## Freeze and check the combinations

[The Rust experiment](policy.rs) switches between existing components.
It does no fitting. The [driver](policy_benchmark.py) checks parameter
hashes against the previous workers. Validation compares every applicable
component with earlier saved counts before opening the new test.

```sh
python3 lab/policy_benchmark.py test freeze validation
"$PY_V2" lab/policy_report.py validation
"$PY_V2" lab/policy_report.py validation --check
python3 lab/policy_benchmark.py freeze --check
python3 lab/policy_benchmark.py score
"$PY_V2" lab/policy_report.py scores
"$PY_V2" lab/policy_report.py scores --check
python3 lab/policy_benchmark.py measure
"$PY_V2" lab/policy_report.py report
"$PY_V2" lab/policy_report.py report --check
```

Run the CPU measurements separately on an idle Mac. The
[report](policy_report.py) checks the timing inputs, estimates and
reference counts against the frozen files. It reconstructs the
decisions in Python and checks that selecting a script is independent
of the model. Paired intervals resample source items within each
source, preserving all related translations or fields and using the
same draws for every method and tokenizer. The length-only bound
uses hindsight. Headroom is a retrospective count of cases in which
a rounded-up allowance was insufficient. See [interpretation](../docs/policies.md).

## Compare local text

After freezing the worker, the [stdin comparison](workload.py) accepts
one JSON string per line and reports aggregate error. It checks the
compiled worker and the chosen family's parameter hashes against the
local manifest. It uses the same assembled Rust operations and pinned
reference as the measurements. Use the [examples](../docs/research.md#try-a-workload-in-the-prepared-checkout)
or check the streaming path on the earlier confirmation panel.

```sh
python3 lab/check_workload.py
```

The [check](check_workload.py) exercises invalid inputs and compares
the weighted errors of six controls against the earlier saved values
for all 19 families. This path does no timing or training.

## Check the standalone candidates

After building the [private catalog](README.md#catalog-of-candidate-archives),
test a [separate Rust consumer](archive_consumer.rs) with the actual
contents of each archive. The smoke test uses o200k and the earlier
complex inputs. The full check uses both new panels and requires the
frozen candidate counts from the scoring step.

```sh
"$PY_V2" lab/check_archive_counts.py --smoke
"$PY_V2" lab/check_archive_counts.py
"$PY_V2" lab/check_archive_counts.py --check
```

The [driver](check_archive_counts.py) checks the ZIP manifests and
hashes, then rebuilds a fresh consumer offline for each family. The
consumer checks both counting modes and their metadata against the
benchmark controls. It also checks both groupings of three fragments,
a changing middle and incremental appends. Fragment and incremental
counts include the whole input, so they can differ from sampled calls.

## One read per two bytes

The [projection study](../docs/projection.md) uses the existing nine
Direct validation workloads and four representative tokenizer families.
Its [fitter](projection_fit.py) reads only the training matrices, aligned
training spans and frozen Direct parameters. The four-byte context is
reduced to one 24- or 26-bit table index in [Rust](projection.rs).
The compiled comparison has separate paths for each layout. Run each
fit separately when memory is limited.

```sh
python3 lab/projection_benchmark.py test
for layout in low22 low33 high22 low02 high02
do
    "$PY_V2" lab/projection_fit.py "$layout"
    "$PY_V2" lab/projection_fit.py "$layout" --check
done
python3 lab/projection_benchmark.py freeze score
"$PY_V2" lab/projection_report.py validation
"$PY_V2" lab/projection_report.py validation --check
python3 lab/projection_benchmark.py measure
"$PY_V2" lab/projection_report.py report
"$PY_V2" lab/projection_report.py report --check
```

The [audit](projection_report.py) recomputes every unsampled ordinary
count up to 4 KiB with the Python indexing function from training.
It separately verifies all three earlier estimators against the
original Direct comparison. The Rust test enumerates every outer-byte
combination on five central pairs, including padding and UTF-8 bytes.

## More information in the same lookup

The [width study](../docs/suffix.md) starts from Direct, reproduces the
earlier Low 02 scores and checks how well additional bits transfer.
Use the same controls as above. Before timing a new run, repeat the
fits with `--check`. The study uses about 8.3 GiB of parameter
files across all tokenizer families and widths combined. The training
matrix and earlier studies require additional space.

```sh
python3 lab/suffix_benchmark.py test
"$PY_V2" lab/suffix_fit.py 2 3 4
"$PY_V2" lab/suffix_fit.py 2 3 4 --others
"$PY_V2" lab/suffix_fit.py 2 3 4 --check
"$PY_V2" lab/suffix_fit.py 2 3 4 --others --check
python3 lab/suffix_benchmark.py freeze validation
"$PY_V2" lab/check_suffix.py
"$PY_V2" lab/suffix_report.py validation
"$PY_V2" lab/suffix_report.py validation --check
```

Freeze both workers before examining the two new panels. The
[width audit](suffix_report.py) needs the earlier [policy scores](policy_report.py)
for those panels.

```sh
python3 lab/suffix_benchmark.py freeze --check
python3 lab/suffix_benchmark.py score
"$PY_V2" lab/suffix_report.py scores
"$PY_V2" lab/suffix_report.py scores --check
python3 lab/suffix_benchmark.py measure
"$PY_V2" lab/suffix_report.py report
"$PY_V2" lab/suffix_report.py report --check
```

The two-, three- and four-bit alternatives have three layouts each. They must
agree on every count. An independent implementation reproduces the
ordinary unsampled counts up to 4 KiB. The [edge check](check_suffix.py)
generates valid UTF-8 near length thresholds and checks reordered
observations against the straight batch. The pilot runs only on the
four families used for earlier validation. The new comparison
uses all 19 families with each width.

## Single-call latency

The [latency comparison](../docs/latency.md) reuses the exact same
executable and input order before shuffling. It needs the audited batch
report and the individual batch runs stored under `target/`.

```sh
"$PY_V2" lab/latency.py --measure
"$PY_V2" lab/latency.py --check
```

The [driver](latency.py) checks every returned count against the
corresponding batch, including the discarded warm-up pass. Only
per-family percentiles are exported. Use `--resume` with `--measure`
to continue an interrupted measurement with the same frozen files.

The separate [follow-up](adjacent_latency.py) checks whether the
four-bit layout that won on throughput also won on individual calls.
It uses the same worker with a new seed and includes the adjacent
four-bit variant. The original measurement only had the adjacent
three-bit version. Keep both for comparison.

```sh
"$PY_V2" lab/adjacent_latency.py --measure
"$PY_V2" lab/adjacent_latency.py --check
```

## Check repeated separators after the policy study

The earlier test exposed a failure on mixed Chinese and ASCII. Its
results now serve as validation for this follow-up. Reserve the
[additional sentences](guard_inputs.py) using the same local XNLI
file and the earlier exclusion lists. The reference driver requires
all of the short inputs to fit inside the Fast budget.

```sh
"$PY_V2" lab/guard_inputs.py
python3 lab/guard_references.py pins --check
python3 lab/guard_references.py references
python3 lab/guard_benchmark.py test freeze validation
"$PY_V2" lab/guard_report.py validation
"$PY_V2" lab/guard_report.py validation --check
python3 lab/guard_benchmark.py freeze --check
python3 lab/guard_benchmark.py score
"$PY_V2" lab/guard_report.py scores
"$PY_V2" lab/guard_report.py scores --check
python3 lab/guard_benchmark.py measure
"$PY_V2" lab/guard_report.py report
"$PY_V2" lab/guard_report.py report --check
```

The [guard driver](guard_benchmark.py) needs the frozen policy worker
and both its earlier validation and test predictions. It copies the
isolated Rust sources and installs [the checks](guard.rs) only in that
copy. A second implementation identifies runs and produces literal
fragments in Python. The unmodified policy executable prices each
one. The [audit](guard_report.py) reconstructs the expected decisions
and compares both implementations, including cached and scalar loops.
No new table fitting is involved. See [the results](../docs/guard.md).

## Build the optional Selective archives

Start from the verified candidate catalog, the policy study and
`docs/archive-check.json`. The [builder](selective_preview.py)
assembles a second edition in a fresh directory per family. It
leaves all original ZIPs and previews intact. It checks the earlier
hashes, enables the multirate loop in the copied Rust crate and adds
[two methods](selective.rs) and one CLI flag.

```sh
"$PY_V2" lab/selective_preview.py --family o200k
"$PY_V2" lab/selective_preview.py
"$PY_V2" lab/selective_preview.py --check
```

Both the generation and the check go through the actual archives.
They run Rust workspace tests, exercise the CLI with valid and
invalid inputs and compile a [separate application](selective_consumer.rs)
that imports each library. They check each mode against frozen
estimates on the two new groups as well as the document, complex
and SQL validation groups. The o200k build has extra Clippy, Wasm
compile and image-metadata checks. The [usage guide](../docs/selective.md)
explains the selection thresholds.

To build ready-to-run executables in the prepared checkout, use
[the local builder](local_cli.py). It works from the checked archives.
The check mode verifies saved hashes and runs the smoke tests again.

```sh
"$PY_V2" lab/local_cli.py
"$PY_V2" lab/local_cli.py --check
```

## Replay raw token budgets

The [decision experiment](../docs/budgets.md) uses existing data from
the policy comparison for validation. Start with the checked policy
report, its isolated Rust sources and the retained worker outputs.
The [separate benchmark](budget_bench.rs) links to that isolated
library. No consumer path consults the exact counter.

```sh
python3 lab/budget_benchmark.py test freeze
python3 lab/budget_benchmark.py freeze --check
"$PY_V2" lab/budget_report.py scores
"$PY_V2" lab/budget_report.py scores --check
python3 lab/budget_benchmark.py measure
"$PY_V2" lab/budget_report.py report --measure
"$PY_V2" lab/budget_report.py report --check
```

Use `--resume` on the two measurement commands to resume an interrupted
run with unchanged inputs. The [driver](budget_report.py) first scores
the decisions across all 19 tokenizers. It then audits four families
against an independent calculation of when an exact count is due.
Every measured operation, including each shuffled warm-up, must return
the expected count. The [reader](budget_card.py) only needs the
aggregate report and the Python standard library.

```sh
python3 lab/budget_card.py --test documents --band 0
python3 lab/budget_card.py --test documents --band 10
python3 lab/budget_card.py --test complex --limit 512 --band 20
```

## Check savings on short phrases

The [phrase experiment](../docs/phrases.md) requires the checked
[Han tables](../docs/han.md), the frozen guard experiment and the
retained calibration files. The only sources of phrase keys and
regression rows are the original calibration texts. Reserve the
new groups separately, excluding the material from the previous
studies. The new reference counts are never read by the fitter.

```sh
"$PY_V2" lab/phrase_inputs.py
python3 lab/phrase_references.py pins --check
python3 lab/phrase_references.py references
"$PY_V2" lab/phrase_fit.py build keys probe fit manifest
"$PY_V2" lab/phrase_fit.py keys probe fit manifest --check
```

The [probe](phrase_bench.rs) checks every previous single-character
price, then scores the punctuation ranges and the distinct two- to
four-character calibration fragments with constant numeric neighbors.
The [fitter](phrase_fit.py) stores a savings entry only for a fragment
that improves on the earlier disjoint pair score. It uses integer
features computed in Rust and independently reproduced in Python.
The second run regenerates the tables and coefficients for every
family and compares the bytes. For a single-family probe use
`--family o200k` on the probe and fit stages.

The [single-score fit](phrase_pack.py) uses one total for all phrase
discounts. The [indexed scorer](packed_phrase.rs) looks up the last
two characters to avoid reading several unrelated entries. Compare
the counts with the direct implementation on every calibration key
and a fixed set of boundary, punctuation, repeat and mixed script cases.

```sh
"$PY_V2" lab/phrase_parity.py
"$PY_V2" lab/phrase_benchmark.py freeze validation
"$PY_V2" lab/phrase_report.py validation
"$PY_V2" lab/phrase_report.py validation --check
"$PY_V2" lab/phrase_benchmark.py freeze --check
"$PY_V2" lab/phrase_benchmark.py score
"$PY_V2" lab/phrase_report.py scores
"$PY_V2" lab/phrase_report.py scores --check
"$PY_V2" lab/phrase_benchmark.py measure
"$PY_V2" lab/phrase_report.py report
"$PY_V2" lab/phrase_report.py report --check
```

The [audit](phrase_report.py) checks every earlier control, both byte
budgets, the two fallback choices and the ordering of all inputs.
On the separator and sentence validation groups and all new
groups, it also reconstructs the individual phrase decisions with
literal substring lookups. A prior worker independently prices the
pieces that take the original byte path. Timing uses four representative
families with three fresh processes each. Use `--resume` with the
measurement stage after an interruption.

To assess the effect of a short input having appeared inside a longer
training record, run the [substring check](phrase_overlap.py). It
reuses the saved scores. A prefix tree matches complete normalized
queries inside one normalized calibration record at a time.

```sh
"$PY_V2" lab/phrase_overlap.py
"$PY_V2" lab/phrase_overlap.py --check
```

## Compare SIMD and scalar corrections

The [difference estimator](../docs/density.md) uses the existing
Fast calibration and validation from the policy comparison. Prepare
that experiment first, including its native build directory.
The [driver](density_benchmark.py) adds an explicit dependency on
Fearless SIMD 1.3.0 in a separate benchmark binary. The no_std
library itself contains the [generic sampling code](density.rs).

```sh
"$PY_V2" lab/density_fit.py
"$PY_V2" lab/density_fit.py --check
"$PY_V2" lab/density_benchmark.py build freeze
"$PY_V2" lab/density_audit.py
"$PY_V2" lab/density_benchmark.py freeze --check
"$PY_V2" lab/density_benchmark.py score
"$PY_V2" lab/density_report.py scores
"$PY_V2" lab/density_report.py scores --check
"$PY_V2" lab/density_benchmark.py measure
"$PY_V2" lab/density_report.py report
"$PY_V2" lab/density_report.py report --check
```

The [fit](density_fit.py) reads the training texts only. It saves
the original per-block prices and two variants that predict
within-text differences, with 48 and 16 coefficients. The
[Python audit](density_audit.py) recomputes each window offset,
byte price and division on deterministic fixtures. The
[report](density_report.py) checks all five original controls and
agreement between the scalar and vector implementations. These
workloads are validation. Use `--resume` after an interrupted
measurement with the same executable and data.

## Check kana and kanji together

The [single-rule comparison](../docs/kana.md) needs the earlier
[Han](../docs/han.md) probe files, [phrase](../docs/phrases.md)
outputs and the additional fields in the same pinned corpora.
First reserve texts and independently verify the references.

```sh
"$PY_V2" lab/kana_inputs.py
python3 lab/kana_references.py pins --check
python3 lab/kana_references.py references
"$PY_V2" lab/kana_fit.py build keys probe compile manifest
"$PY_V2" lab/kana_fit.py keys probe compile manifest --check
```

The [builder](kana_fit.py) creates the alphabet, observed calibration
fragments and synthetic combinations, then probes and compresses
each family separately. The second pass verifies every generated
byte. The [Rust worker](kana_bench.rs) contains the frozen controls
and the new estimators together. To try one family, use `--family o200k`
on the `probe compile` steps.

```sh
"$PY_V2" lab/kana_benchmark.py freeze validation
"$PY_V2" lab/kana_report.py validation
"$PY_V2" lab/kana_report.py validation --check
"$PY_V2" lab/kana_benchmark.py freeze --check
"$PY_V2" lab/kana_benchmark.py score
"$PY_V2" lab/kana_report.py scores
"$PY_V2" lab/kana_report.py scores --check
"$PY_V2" lab/kana_benchmark.py measure
"$PY_V2" lab/kana_report.py report
"$PY_V2" lab/kana_report.py report --check
```

The [audit](kana_report.py) minimizes cost over literal substrings
and compares all route decisions, including positions with marks,
ASCII or emoji in the middle of an input. It calls the previous
worker to price uncovered spans. It also compares all earlier
controls on the new tests. Use `--resume` on the measurement
command after an interruption.

The [overlap test](kana_overlap.py) uses the same frozen scores. It
checks for whole normalized substrings in the original calibration
and separately rules out every familiar supported four-character
sequence using the saved nonzero frequencies.

```sh
"$PY_V2" lab/kana_overlap.py
"$PY_V2" lab/kana_overlap.py --check
```

## Check longer phrases

The [sparse row experiment](../docs/lexicon.md) uses only the pinned
local assets, the command archive, Korean PAWS-X pairs
from the field test and the earlier CMRC file. It requires the kana
comparison above. Reserve commands and questions separately.

```sh
"$PY_V2" lab/lexicon_inputs.py
python3 lab/lexicon_references.py pins --check
python3 lab/lexicon_references.py references
```

Build in the ignored tree. The [compiler](lexicon_fit.py) uses
the tokenizer environment for decoded proposals and the numeric
environment for array operations. Every actual price comes from
the pinned counter. Keep the generated proposals and indices local.

```sh
"$PY_V2" lab/lexicon_fit.py build
"$PY_V2" lab/lexicon_fit.py calibration
"$PY_V2" lab/lexicon_fit.py calibration --check
python3 lab/lexicon_fit.py hints
python3 lab/lexicon_fit.py hints --check
"$PY_V2" lab/lexicon_fit.py probe compile manifest
"$PY_V2" lab/lexicon_fit.py probe compile manifest --check
"$PY_V2" lab/lexicon_trie.py
"$PY_V2" lab/lexicon_trie.py --check
```

The [worker](lexicon_benchmark.py) reuses the earlier implementation
for ordinary text and checks it against the previous executable.
The [reverse trie](lexicon_trie.py) must recover all original keys
and savings and give the same estimates as the list implementation.
The [audit](lexicon_report.py) recovers the complete table entries,
compares them with the uncompressed proposal list after pruning,
and prices every accepted input against all original proposals.
For repeated separators it finds the splits with a Python regular
expression and asks the previous executable for both Fast and
Selective costs of the runs and gaps. It checks the capped versions
at the whole-input boundary. The optional 64 KiB price shortcut
must give the same counts as the separated version on every text.
The audit saves a digest of each checked output. Reporting requires an
identical set of files. All scores are checked before timing.

```sh
"$PY_V2" lab/lexicon_benchmark.py freeze validation
"$PY_V2" lab/lexicon_report.py audit-validation
"$PY_V2" lab/lexicon_report.py validation
"$PY_V2" lab/lexicon_report.py validation --check
"$PY_V2" lab/lexicon_benchmark.py freeze --check
"$PY_V2" lab/lexicon_benchmark.py score
"$PY_V2" lab/lexicon_report.py audit-score
"$PY_V2" lab/lexicon_report.py scores
"$PY_V2" lab/lexicon_report.py scores --check
"$PY_V2" lab/lexicon_overlap.py
"$PY_V2" lab/lexicon_overlap.py --check
"$PY_V2" lab/lexicon_report.py audit-score --check
"$PY_V2" lab/lexicon_report.py audit-validation --check
"$PY_V2" lab/lexicon_benchmark.py measure
"$PY_V2" lab/lexicon_report.py report
"$PY_V2" lab/lexicon_report.py report --check
```

Use `--resume` on the measurement step after an interruption.
The source, build, parameter and input hashes must still match.

The [overlap check](lexicon_overlap.py) reports the inputs absent
even as normalized substrings of calibration texts, the subset
longer than ten characters and the common source IDs that survived
in all three languages.

To test single-character edits at the two phrase limits, use the
[edge generator](lexicon_edges.py). It makes a separate set of
synthetic cases from the reserved requests. The command texts can
occur in multiple cases. Do not add these results to the count of
independent inputs. The reference tokenizer runs first. The report
also checks every reference against regular Tocolo.

```sh
python3 lab/lexicon_edges.py labels
python3 lab/lexicon_edges.py labels --check
"$PY_V2" lab/lexicon_edges.py report
"$PY_V2" lab/lexicon_edges.py report --check
```

## Check edits at sampling boundaries

Start with the [longer phrases study](#check-longer-phrases),
including both the reverse trie and the synthetic edge check.
[Build](grid_build.py) in a new private crate. The build copies
the previous sources and enables the [grid scorer](grid.rs) there.
The [input generator](grid_inputs.py) draws from four of the earlier
validation groups. It uses a fixed seed for lengths, rows and byte
offsets. An edit adds one Unicode scalar and may add several bytes.

```sh
"$PY_V2" lab/grid_build.py
"$PY_V2" lab/grid_inputs.py make
"$PY_V2" lab/grid_inputs.py make --check
python3 lab/grid_inputs.py labels
python3 lab/grid_inputs.py labels --check
```

The [runner](grid_benchmark.py) pins the source, executable, tables,
inputs and references together. First check all earlier text groups.
For the two prefix methods, use the previous executable to price
every distinct accepted prefix as a separate string. Check all
remaining tails with the four-byte method.

The [NumPy check](grid_audit.py) starts with all byte pairs and
discards the losing blocks at each level. The Rust scorer works
from the opposite direction, visiting only the blocks it needs.
For very short texts, simple numeric strings and repeated characters,
the earlier full scorer provides a separate control. Reporting
requires a matching digest for every input and output used in the
audit. The [report](grid_report.py) also checks individual reference
counts against regular Tocolo on every edited string. The two
scoring passes reuse only the earlier tables. No fitting uses the
edited texts.

```sh
"$PY_V2" lab/grid_benchmark.py freeze validation
"$PY_V2" lab/grid_report.py audit-validation
"$PY_V2" lab/grid_report.py validation
"$PY_V2" lab/grid_report.py validation --check
"$PY_V2" lab/grid_benchmark.py freeze --check
"$PY_V2" lab/grid_benchmark.py score
"$PY_V2" lab/grid_report.py audit-edits
"$PY_V2" lab/grid_report.py scores
"$PY_V2" lab/grid_report.py scores --check
"$PY_V2" lab/grid_report.py audit-validation --check
"$PY_V2" lab/grid_report.py audit-edits --check
"$PY_V2" lab/grid_benchmark.py measure
"$PY_V2" lab/grid_report.py report
"$PY_V2" lab/grid_report.py report --check
```

The labeling and measurement steps accept `--resume` after
interruption. For a small deterministic check of the calculations,
run `"$PY_V2" -m unittest discover -s lab -p test_grid.py`.
Use `python3 lab/scorecard.py --test grid-documents --all-methods`
to inspect the saved timings without rebuilding.

## Check proposed edits

Use the same documents as the [sampling experiment](#check-edits-at-sampling-boundaries).
To preserve the comparison, run that experiment through
`validation --check` and run the following first block before
scoring any reserved edits. [The second worker](steady_benchmark.py)
adds a local, unsampled score to an isolated copy of the first
worker's Rust crate. It uses exactly the same learned tables.

```sh
"$PY_V2" lab/steady_benchmark.py build
"$PY_V2" lab/steady_benchmark.py sites
"$PY_V2" lab/steady_benchmark.py sites --check
"$PY_V2" lab/steady_benchmark.py freeze validation
"$PY_V2" lab/steady_report.py audit-validation
"$PY_V2" lab/steady_report.py validation
"$PY_V2" lab/steady_report.py validation --check
```

Complete the sampling experiment's scoring step. The second
[report](steady_report.py) compares controls against the original
outputs and uses a separate sum over even and odd starts to verify
all three new estimates. The [Rust worker](steady_bench.rs) checks
previews against full estimates before measurements. It checks all
edits in the full set and the repeated calls at cached sites on the
smaller timing subsets. Check the results before measuring either
executable. Run the two measurement jobs one at a time.

```sh
"$PY_V2" lab/steady_benchmark.py freeze --check
"$PY_V2" lab/steady_benchmark.py score
"$PY_V2" lab/steady_report.py audit-edits
"$PY_V2" lab/steady_report.py scores
"$PY_V2" lab/steady_report.py scores --check
"$PY_V2" lab/steady_report.py audit-validation --check
"$PY_V2" lab/steady_report.py audit-edits --check
"$PY_V2" lab/steady_benchmark.py measure
"$PY_V2" lab/steady_report.py report
"$PY_V2" lab/steady_report.py report --check
```

Use `--resume` after an interrupted timing run. The saved
scorecard distinguishes the first proposal from later proposals.
See `python3 lab/scorecard.py --test live-medium --relative steady`.
Use `--proposals 4` to include preparation once every four suggestions.

### Replay digits and structured strings

The [supplement](steady_stress.py) checks totals separately on the
[earlier digit runs](../docs/numbers.md) and [structured inputs](../docs/structure.md).
It verifies the saved independent references against regular Tocolo,
checks controls from the earlier calibration study and recalculates
the local scores in Python. These are validation data. No text here
contributes to the edit timing.

```sh
"$PY_V2" lab/steady_stress.py
"$PY_V2" lab/steady_stress.py --check
```

## Build the draft examples

Build the [Selective archives](#build-the-optional-selective-archives)
first. The [optional extension](draft_preview.py) reads a local ZIP
after checking its SHA-256 against the tracked catalog. It adds the
draft methods, the Rust implementation used for the comparison
and a CLI example to a fresh package. It leaves the ZIP unchanged.
For one family, Python's standard library and a Rust toolchain suffice
once the archive is present. Choose a destination that does not exist.

```sh
python3 lab/draft_preview.py prepare o200k target/my-draft
cd target/my-draft
cargo test --locked --offline --release --workspace
printf '%s' 'A blue sky' | cargo run --example light-edit --locked --offline --release -- 2 6 clear
cd ../..
```

For the full audit, finish the [edit report](#check-proposed-edits)
first. Use the lab environment and the 19 source archives.

```sh
"$PY_V2" lab/draft_preview.py audit
"$PY_V2" lab/draft_preview.py audit --check
(cd dist/research/draft/bin && shasum -a 256 -c SHA256SUMS)
```

The [consumer](draft_consumer.rs) replays every input through all
five estimator methods. It checks the two new results, their metadata
and the three previous counters against the saved predictions. It
also checks insertion, cached replacement, deletion and reversal
against freshly assembled strings. The supervisor checks the CLI
with invalid byte ranges, malformed UTF-8 and empty strings. The
first build also checks the o200k library for `wasm32-unknown-unknown`.
The [receipt](../docs/draft-check.json) includes digests of the
source, parent ZIP, results and host binaries. Binaries depend on
the local toolchain. Only the receipt belongs in version control.

## Check space handling in Korean

Run the [longer phrase study](#check-longer-phrases) first. This
is a speed experiment on the earlier validation data. It neither
requires nor uses additional pricing data. The [Rust loops](hangul.rs)
try restricted input shapes and fall back to the earlier rule.
[The worker](hangul_bench.rs) checks each successful shortcut before
serving counts. The [supervisor](hangul.py) compares the result on
every input with the saved outputs from the previous executable.
The timings include the cost of unsuccessful attempts.

```sh
"$PY_V2" lab/hangul.py build
"$PY_V2" lab/hangul.py freeze score scores
"$PY_V2" lab/hangul.py freeze scores --check
"$PY_V2" lab/hangul.py measure
"$PY_V2" lab/hangul.py report
"$PY_V2" lab/hangul.py report --check
```

Use `--resume` on the timing run if necessary. Compare the saved
results with `python3 lab/scorecard.py --test hangul --relative separated`.
