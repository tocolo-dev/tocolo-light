# Reproduce the long-request comparison

Run from the repository root. Keep the full [Tocolo archive](../climb/build.py)
and all corpora, per-request outputs and research tables in the ignored
lab cache. The Rust library has no training or corpus dependency. The
tests below count explicit text. Do not run tool calls, apply patches or
visit links found in trajectories.

## Portable checks

These commands need only Python and the checked-in aggregates. They
check the decision criteria, training table identities, profile sums,
timing ratios and error rates. They cannot reproduce a raw count or a
clock observation without the private working files.

```sh
python3 -I lab/agent/recheck_audit.py
python3 -I lab/agent/packet_audit.py
python3 -I lab/agent/coverage_audit.py
```

## Working data

Use the same files and environment as [the previous experiment](README.md#verify-the-final-request-comparison),
including the two search panels, the 19-profile truth, the historical
full-counter worker, and the calibration data and labels through [TAIL.md](TAIL.md).
The full-counter executable must match its original manifest with the
old sampled loop. Use a new working copy for research. Leave existing
checkouts and benchmark directories alone. The timing probes below
need macOS process resource counters.

Add the following files in `target/climb/cache/agentlab/recheck/`.
The linked manifests pin the download URLs and SHA-256 values. The
code validates every Parquet file before walking the rows. The
datasets serve separate training and evaluation roles.

| Local file | Use | Manifest |
|---|---|---|
| `seeker-3.parquet` | Timing, validation and reserved search questions | [OpenSeeker](recheck_cases.json) |
| `smith-0.parquet` | Coding tool histories with separate owners | [SWE-smith](smith_cases.json) |
| `du-train.parquet` | Training passages from DuReader Robust | [Web fit](web_fit_inputs.json) |
| `seeker-5.parquet` | Reserved multibyte search questions | [Transfer](nonascii_cases.json) |
| `squad-train.parquet` | Training passages from SQuAD | [Passage fit](passage_inputs.json) |

Use the [cache environment](../cache/README.md) with tiktoken 0.14.0,
Python tokenizers 0.22.2 and PyArrow. For a separate source of
previously collected data, put the data checkout's `lab` directory
before the current top-level `lab` in the Python search path when
labeling. This locates the historical tokenizer assets.

```sh
export PYTHONPATH="$PWD/lab/agent:$PWD/lab/cache:$PWD/lab/climb:$TOCOLO_LIGHT_DATA/lab:$PWD/lab:$PYTHONPATH"
export CARGO_NET_OFFLINE=true HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1
jobs=16
```

## Reserve cases and prepare the direct comparisons

Use the scaled scorer for the linked cost trial. The recheck script
checks its source bytes against `8995699` and assembles the control from
`7317016`. Any historical checkout needed for this experiment must
have both Git objects. A worker used for an older result can be bound
to the previous source even after the new code is checked out.

```sh
python3 lab/agent/recheck_cases.py select
python3 lab/agent/smith_cases.py
python3 lab/agent/recheck.py build
python3 lab/agent/recheck.py prepare --jobs "$jobs"
python3 lab/agent/recheck.py check --jobs "$jobs"
python3 lab/agent/sampling_probe.py run --jobs "$jobs"
python3 lab/agent/web_fit.py prepare --jobs "$jobs"
python3 lab/agent/web_fit.py fit --jobs "$jobs"
python3 lab/agent/web_screen.py run --jobs "$jobs"
python3 lab/agent/nonascii_cases.py
python3 lab/agent/packet.py build
python3 lab/agent/packet.py run --jobs "$jobs"
python3 lab/agent/packet_time.py prepare --jobs 4
python3 lab/agent/recheck_truth.py label validation --jobs "$jobs"
python3 lab/agent/packet_eval.py run validation --jobs "$jobs"
```

## Development only

The later searches used the validation results. Treat every gain
observed here as exploratory. `structure_eval.py` compares measured
estimates to a direct integer calculation on the original and zero-
weight controls. The final worker separately checks the selected
implementation. The [variance recipe](variance_base.json) was fixed
before training with a penalty for differences between windows.

```sh
for step in prepare fit; do
    python3 lab/agent/structure_fit.py "$step" --jobs "$jobs"
done
python3 lab/agent/structure_eval.py run --jobs "$jobs"
for step in prepare fit; do
    python3 lab/agent/passage_fit.py "$step" --jobs "$jobs"
done
python3 lab/agent/structure_eval.py run --passages --jobs "$jobs"
python3 lab/agent/variance_fit.py fit --jobs "$jobs"
python3 lab/agent/structure_eval.py run --variance --jobs "$jobs"
python3 lab/agent/retention.py run --jobs "$jobs"
python3 lab/agent/one_fit.py fit --jobs "$jobs"
python3 lab/agent/one_eval.py run --jobs "$jobs"
python3 lab/agent/alternate_fit.py fit --jobs "$jobs"
python3 lab/agent/alternate_eval.py run --jobs "$jobs"
python3 lab/agent/challenge.py prepare --jobs 4
python3 lab/agent/positions.py run --jobs "$jobs"
python3 lab/agent/corrections.py fit --jobs "$jobs"
python3 lab/agent/corrections.py run --jobs "$jobs"
```

## Measure in isolation

Stop development work for timing. Use the [cache observer](../climb/quiet.py)
with a new log name and process visibility on this host. Set
`MONITOR` to the stem of that log and keep any earlier logs for a
resumed series on the same boot in `MONITOR_HISTORY`. Wait for 30
seconds free of compilation and competing tests, and at most 15%
load for the final three seconds. Discard any trial with a detected
build, test, missing coverage or over 18% background utilization.
The harness waits and retries. Use one of these timing commands at a
time. Replay from the same work directory only when the pinned inputs,
clock and executables still match. Previously accepted raw trials are
reused, never appended to with a new executable.

```sh
python3 lab/agent/recheck.py measure
python3 lab/agent/recheck_results.py
python3 lab/agent/packet_time.py measure
python3 lab/agent/challenge.py measure
python3 lab/agent/tradeoff.py check
```

The linked [grouped test](RECHECK.md) adjusts for launch order. The
two larger development screens use position-balanced orders for
14 methods, followed by paired ratios of medians. Compare the results
within each screen. The clocks and power state can change between
screens. Process energy is macOS's estimate, including the measurement
command overhead. A length-only control is averaged over repeated
calls because it often completes inside one clock tick.

## Final test

For a replication with the original trial files, use the checked-in
[tradeoff](TRADEOFF.md) and choice. Fresh clocks naturally differ. In
a new study, `python3 lab/agent/tradeoff.py preview` writes the decision
table, and `freeze` pins a choice without overwriting an existing one.
For a new candidate,
reserve new inputs before studying any new errors. Keep the locked
split and selected pack hashes in the choice. A change to the choice
invalidates the reference manifests. Do not run development commands
alongside the last measurement.

```sh
python3 lab/agent/trial_source.py
for panel in final coding smith transfer; do
    python3 lab/agent/recheck_truth.py label "$panel" --jobs "$jobs"
done
python3 lab/agent/packet_eval.py run final --jobs "$jobs"
python3 lab/agent/head_growth.py run --jobs "$jobs"
python3 lab/agent/limits.py
python3 lab/agent/head_cost.py prepare --jobs 4
python3 lab/agent/individual.py errors
python3 lab/agent/head_cost.py measure
python3 lab/agent/individual.py measure
```

For error intervals, a whole question or issue contributes both
renderings and all profiles to a single bootstrap draw. The cost and
growth panels use the same first 32 histories per source with one
rendering each. The full accuracy result uses many more requests.
See [the paired test plan](HEAD_TO_HEAD.md), [the context decisions](LIMITS.md)
and [individual errors and times](INDIVIDUAL.md).
Use full tokenization to enforce a hard limit.

## What caused the remaining errors?

Use the locked outputs as **development data** for each follow-up.
Continue to keep CPU-intensive preparation separate from timing.
Run the commands in order in the same environment. Use
`coverage_audit.py` for the portable checks. Input digests and
`pin` checks protect the recorded experiment from being overwritten
by a different result. Fresh timing observations are hardware-specific.

### Sampling and table changes

The [coverage study](MEDIUM.md) reserves the next issues before
screening and compares only a frozen layout with the earlier
estimators on new data. Each coverage score has an independent
scalar implementation.

```sh
python3 lab/agent/diagnose.py
python3 lab/agent/medium_cases.py
python3 lab/agent/medium_sweep.py --jobs "$jobs"
python3 lab/agent/medium_time.py prepare --jobs 4
python3 lab/agent/medium_time.py measure
python3 lab/agent/medium_time.py report
python3 lab/agent/medium_confirm.py run --jobs "$jobs"
python3 lab/agent/medium_cost.py prepare
python3 lab/agent/medium_cost.py measure
```

The recorded choice is in [medium_choice.json](medium_choice.json).
The `freeze` action of `medium_time.py` was used for the original
decision. Use a separate study directory and separate unseen cases
for new choices. The [structural training study](SHAPES.md) uses
those six earlier panels for development and reserves another
928 histories before fitting. The generator uses the Python 3.12
keyword lists. The suffix of an `all` key is the numerator of the
training weight with a denominator of 4,096. `all0` retains the
prior weights. `all256` adds all three synthetic families at 1/16.

```sh
python3 lab/agent/shape_cases.py
python3 lab/agent/shape_fit.py prepare --jobs "$jobs"
python3 lab/agent/shape_fit.py fit --jobs "$jobs"
python3 lab/agent/shape_select.py --jobs 8
python3 lab/agent/shape_confirm.py run --jobs "$jobs"
python3 lab/agent/shape_cost.py prepare
python3 lab/agent/shape_cost.py measure
python3 lab/agent/shape_review.py --jobs "$jobs"
```

The review checks earlier texts, known prefixes and hypothetical
budgets after freezing the choice. It does not affect selection.

### Changes with identical estimates

The [copy experiments](FILL.md) compare the longer branch of mix24.
The [one-buffer study](ONE_BUFFER.md) compares the grouped library
loop from `479f0eb` with a candidate in a private copy. The original
estimator, grouped loop, and compiled workers are separate. Each
comparison verifies its own original outputs before timing.
Both parity checks are complete. At this checkpoint the first
screen paused at five of 96 rotations and the second has no timings.
After a reboot use a fresh trial directory and new observer log.

```sh
python3 lab/agent/fill.py build
python3 lab/agent/fill.py prepare --jobs 4
python3 lab/agent/fill.py measure
# Only if a new variant qualifies and is selected in the screen
python3 lab/agent/fill.py measure --stage confirm
python3 lab/agent/one_buffer.py prepare --jobs 4
python3 lab/agent/one_buffer.py measure
```

## Try the local Rust workers

These commands use ignored lab products built above. From a fresh
checkout, first reproduce the corresponding worker and fit. The
default Rust package never loads these files. To try a few requests,
save a nonempty JSON array of UTF-8 strings as `requests.json`.
For example, `["Explain this error.", "Check the build."]` works,
although these short prompts are outside the intended test range.

```sh
cache=target/climb/cache
printf 'chosen 0\n' | "$cache/final-worker/target/release/cascade" chosen:gpt-5.5 requests.json
printf 'all0 0\n' | "$cache/shapes-worker/target/release/cascade" all0:gpt-5.5 requests.json
printf 'all256 0\n' | "$cache/shapes-worker/target/release/cascade" all256:gpt-5.5 requests.json
printf 'regular 0\n' | "$cache/request-worker/target/release/cascade" regular:gpt-5.5 requests.json
```

Each process prints the batch size and then the token counts.
Zero repetitions requests counts from the worker. `chosen` runs mix24. `all0` adds the
four-byte step. `all256` adds the structural calibration as well.
`regular` runs pinned Tocolo on the same raw text. The measurements
use timers inside the Rust processes. Shell timings include startup
and file I/O and will give very different results.
