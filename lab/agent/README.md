# Counting a growing request

Read the [results and guidance](../../docs/agent-counting.md) alongside
the [confirmation plan](CONFIRM.md). For the later long-request study
see the [first-pass results](../../docs/agent-first-pass.md) and
[reproduction and portable checks](FIRST_PASS.md).

An agent choosing which tool output fits in a long request has two distinct
jobs. An unchanged prefix can be reused after an append. A large new request
or an edit near the beginning needs its own count. Inspect both. Treat a
reset after compaction, an edited system prompt, a different chat template
or a model switch as a new prefix.

## Frozen input

Read the first raw shard of [SWE-Gym OpenHands trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories).
The [manifest](issues.json) includes the revision, source and text digests.
Keep the downloaded parquet file, transcripts, IDs, model files and all
per-request results under ignored `target/`. Treat the data as inert text.
Do not fit or calibrate on these rows.

Serialize the tool definitions once, then one compact JSON record per
message, with sorted keys, literal UTF-8 and null object fields removed.
End each request immediately before a new assistant answer. Replay the
last eight such changes with at least 65,536 bytes before those changes.
Each addition usually contains the assistant's action and a subsequent tool
result or user message. Do not count the answer after the last request.
Pick one qualifying trajectory per issue by deterministic hash order,
then choose 128 distinct issues independently by hash order. Time the
first 32. The selection and lengths are fixed in [traces.py](traces.py).

This is a replay of **raw text**. It does not simulate a particular chat
template, context compression or provider billing. It includes code and
tools. It does not measure image, audio, reasoning or hidden system tokens.

## Comparisons to run

Use GPT-5.5 (o200k), Gemma 4, Llama 4, Qwen 3.5 and Qwen 4. Check full
Tocolo from the [pinned archive](../climb/build.py) against independent
raw-text counts at all 1,152 request boundaries per profile. Include its
default sampled estimator and its own incremental `stream().push`.
Use the official [Tokenizers 1.0.0](https://huggingface.co/blog/tokenizers-v1-release)
Rust crate, the same artifacts and no padding, truncation or wrapper
tokens. For tiktoken rank files convert ordinary text only via a byte BPE
with the original regex. Validate every Rust ID sequence by a digest
of its little-endian unsigned 32-bit IDs against the independent encoder.
Report any disagreement, including a failed conversion. Time `encode_into`
with a reused buffer. It produces IDs where the counters only need a length.

* Count a fresh final request with bytes and Unicode scalars divided by
  four (ceil), both Pair128 budgets, an unthinned scan, full and sampled
  Tocolo, and Tokenizers. Include the two-alignment scan as a diagnostic.
* Count each growing request again from scratch as a control. Compare
  against exact streaming and Light v3 streaming from the beginning.
* If a trustworthy count of the exact seed text already exists, try
  adding bytes / 4, Pair128 or exact standalone delta counts. Even exact
  standalone encodings can miss merges across a join.
* Try [rolling Pair128](state.rs) at strides two and one. Compute the
  difference between unrounded whole-text scores, correcting the joins
  from three saved bytes. Use a known count once and never replace it
  with fresh truth inside the eight turns. Compare with an estimated
  prefix and with scanning everything once from an empty state. No
  sampling or run shortcuts on the rolling path.

The main test is 10× speed over full Tocolo and at most 5% weighted
absolute percentage error on the **same** profile and workload. Compare
one-shot requests against full recounts, appends against Tocolo streaming.
For appends use the actual **new tokens per turn** as the primary error
metric. Compute the sum of absolute errors of differences divided by
the sum of absolute reference differences. Show resulting whole-request
error separately, drift at the last turn, worst misses and undercounts.
An exact seed can make the latter look good even for a weak delta.
Also report whether a 5% or 10% safety margin would still underestimate.
Do not treat a margin as a guaranteed bound.

## Timing

Use separate fresh Rust processes for a single traversal of the final
requests and for the sequence of eight updates. Preassemble requests.
Set up a four-thread Rayon pool for all implementations. Keep the raw
counter on its normal calling thread and allow internal parallelism.
Measure state creation and counting the prefix separately from the
following 256 updates. Round-robin sessions, preserve order inside
each session and capture every result in the timed loop. Check every
timed output against the saved predictions. Do not include parsing,
counter construction or IPC in wall time. Report macOS estimated process
energy, CPU time and the empty-command energy floor separately.

Run 11 rotations per profile per operation. Rotate order with a 70 ms
pause between processes. Apply the same [quiet CPU rules](../cache/PROTOCOL.md)
and independently re-read the observed host trace before reporting results.
Use median ns per request or update across rotations and matched profile
ratios. No timing claims based on a saturated or overlapping host.

## Additional checks and a second set of issues

Two [budget diagnostics](risk.py) use 16,384, 32,768, 65,536 and
131,072 tokens as hypothetical input budgets. For a new request,
test the final string. For an append, consider the decision only when
the previous request truly fit. Count overflows accepted by an estimate
even with 0%, 1%, 2%, 5% or 10% of the budget held back. Count exact
rechecks for the remaining decisions. These thresholds describe tests
and do not assert actual provider limits.

For [fragmentation](fragments.py), split every addition into eight and
then 64 small writes at Unicode scalar boundaries. Demand exactly the
same end-of-turn count for each rolling estimator. Check whether adding
independently rounded counts has that property.

Reserve [a second panel](confirm.json) of 128 issues from the next shard
with the same size and turn thresholds. Exclude every issue in the first
panel and verify that no final text is duplicated. Do not inspect its
counts or use its timings to choose parameters. The original panel can
then be used to screen more frugal sampling methods.

## Reproduce the first panel

Use the environment from the [cache experiments](../cache/README.md).
The Python labelers use the separately pinned encoding assets, tiktoken
0.14.0 and Python tokenizers 0.22.2. They never use the Rust worker as
truth. `pyarrow` reads the raw input. Set `TOCOLO_LIGHT_DATA`, `REVIEW_CACHE`,
`PYTHONPATH`, and the local tiktoken cache as described there. Disable
network access during labeling and builds. Verify the [corpus digest](issues.json)
after downloading to `target/climb/cache/agentlab/openhands-0.parquet`.
Stage the [second shard](confirm.json) alongside it as `openhands-1.parquet`.

From the project root on the development Mac, independent episodes
and compiles can use all 18 logical CPUs. The labels and the release
workers are identical in serial mode. Keep development and timed work
in separate phases.

```sh
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=18
python3 lab/agent/traces.py build
python3 lab/agent/confirm_inputs.py
TOKENIZERS_PARALLELISM=false python3 lab/agent/truth.py label --jobs 18
python3 lab/agent/native.py build
python3 lab/agent/agent_counts.py score --jobs 5
python3 lab/agent/risk.py
python3 lab/agent/fragments.py
python3 lab/agent/grid.py
python3 lab/agent/prefix.py
python3 lab/agent/patterns.py
```

## Reproduce the second panel

Retain the original labels, assets and both shards. Reconstruct both
workers with the pinned [pre-stream library sources](../cache/pair_check.py).
The confirmation build extends only its own private worker. The
[linked worker](linked.py) uses the current local Rust library directly.

```sh
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=18
python3 lab/agent/confirm_build.py
TOKENIZERS_PARALLELISM=false python3 lab/agent/confirm_truth.py label --jobs 18
python3 lab/agent/confirm.py score --jobs 5
python3 lab/agent/linked.py build
python3 lab/agent/linked.py check --jobs 5
python3 lab/agent/linked_time.py check --jobs 5
```

The second-panel command also tests the alternate kernels on the first
panel. The [linked comparison](results/integrated/parity.csv) covers a
known prefix, estimated prefix and full scan from zero. It requires
each result at the original turn boundaries to match the corresponding
prototype, even when each new message is split into 8 or 64 writes.
The [linked timing study](LINKED.md) also captures every intermediate
count in the smaller timed set for verification. The independent
tokenizers check each standalone piece.

## Measure after all development work finishes

Use the live observer and `MONITOR` variables in the cache guide for
each command. This requires Apple silicon macOS. Do not run this at
the same time as development work. Rerun the report without timing by
replacing `measure` with `report`. Do not mix binaries, data, host
observer sessions with overlapping timestamps, or harness versions.

```sh
python3 lab/agent/agent_times.py measure
python3 lab/agent/confirm_times.py measure
python3 lab/agent/linked_time.py measure
```

The separate [worker](native.py) links [Tokenizers 1.0.0](Cargo.lock).
Its [encode_into path](https://github.com/huggingface/tokenizers/blob/v1.0.0/tokenizers/tk-encode/src/tokenizer/pipeline/mod.rs)
is for single requests with reusable output. Measure the counts
produced by the Rust implementations, without Python binding costs.
The per-message JSON is held locally, independently of the worker.
The [reference hashes](truth.json) record both converted encodings and
original model files. For tiktoken the ordinary merge ranks and regex
are translated to the ByteLevel serialization in [truth.py](truth.py).
This is a local conversion, with no claim of provider support.

## Reading the reports

Use [accuracy.csv](results/accuracy.csv) for each profile. Each error
rate divides the sum of absolute token differences by the sum of the
corresponding true counts. Rows called `delta` compare the changes in
successive counts over 1,024 additions. `total` compares all 1,024
resulting requests. `net` compares the net growth from start to finish
over 128 sessions. `end` compares the final 128 requests. A sampled
counter can estimate a total accurately while its sample locations move
enough to make differences unreliable. Keep negative changes in the data.

`pair` and `half` recount the entire request with two sampling budgets.
`scan` and `both_scan` process every byte from an empty initial state.
The former predicts adjacent pairs, the latter averages both alignments.
`legacy` uses the existing Light v3 stream. `auto` estimates the first
prefix once with Pair128 and rolls forward without an exact count.
`rolling` starts at the known raw count, then uses single-alignment
unrounded changes. `both` uses the known count with both alignments.
`pair_add`, `bytes_add`, `exact_add` and `hf_add` add independently
counted chunks after the same known count. Even if correct on these
newlines, adding standalone token counts is unsafe in general. For
example, a chunk could split a word in the middle.

In [controls.csv](results/controls.csv), compare the full ID-sequence
digests as well as counts. The Qwen 3.5 and Qwen 4 sequences in this
first panel have identical digests for all 1,152 requests. Preserve both
profiles and both timing rows. When pooling the first panel, include
GPT-5.5, Gemma 4, Llama 4 and Qwen 4, counting the common Qwen sequences
once. The two Light packs can still make different predictions.

See [input sizes](results/sizes.csv), [per-budget results](results/budgets.csv)
and [the fragmentation check](results/fragments.csv) for diagnostics.
After opening these results, use this panel for development only.
The [sampling grid](grid.py) explores shorter **fixed** sample limits on
final requests and on each added message. A sampled update can depend on
how a message is split. Check the independent calculations against the
full scan, both integrated sampling budgets and the rolling predictions
before comparing [grid results](results/grid.csv).

## Reproduce the third and fourth panels

Use the [sparse study](RESIDUAL.md) for the third set, then the
[warning study](WARNING.md) for the fourth. The sparse study uses
the existing calibration windows and the long panels from the seventh
and eighth draws. The fourth set uses the original scores. The inputs
come from the same second shard as the confirmation set. Every selection
checks earlier issue IDs and full text before writing a manifest.
Keep the calibration, labeling and worker builds separate from timing.

```sh
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=18
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 lab/agent/residuals.py --jobs 18
python3 lab/agent/residual_fit.py --jobs 18
python3 lab/agent/residual_screen.py --jobs 18
python3 lab/agent/residual_worker.py
python3 lab/agent/residual_check.py --jobs 18
python3 lab/agent/residual_cases.py select
TOKENIZERS_PARALLELISM=false python3 lab/agent/residual_cases.py label --jobs 18
python3 lab/agent/residual_eval.py score --jobs 5
python3 lab/agent/repetition.py
python3 lab/agent/residual_cases.py select --fourth
TOKENIZERS_PARALLELISM=false python3 lab/agent/residual_cases.py label --fourth --jobs 18
python3 lab/agent/warning_build.py
python3 lab/agent/warning_eval.py score --jobs 5
python3 -I lab/agent/audit.py --accuracy-only
```

The [development screen](results/repetition.csv) combines the first
three sets. The [fourth set](results/repetition/warnings.csv) counts
each flagged message only once in `flagged`. The `pooled` rows count
an underprediction separately per distinct reference and message.
A large miss is a shortfall of at least 512 tokens on an addition. A
severe miss also exceeds 10% of that addition. The missed-token columns
use true minus predicted. A negative minimum indicates an overestimate.

After development, use the live observer as above. These runs cover
256 and 1,024 updates respectively per method and rotation. The latter
covers the entire fourth set so every trigger contributes to timing.

```sh
python3 lab/agent/residual_times.py measure
python3 lab/agent/residual_times.py measure --warnings
python3 -I lab/agent/audit.py
```

## Calibration on separate coding issues

See [ADAPT.md](ADAPT.md) for selection and tests. Stage the two
remaining raw parquet shards from the same pinned revision as
`target/climb/cache/agentlab/openhands-1.parquet` and
`openhands-2.parquet`. The [input script](adapt_inputs.py) checks
file digests and lengths. The earlier calibration windows, estimates,
independent encoders, corpus files and compiled workers are prerequisites.
Reuse the shell environment above. For offline training, select the
number of workers for the host. On this 18-core Mac, separate workers
can use both kinds of cores. The scripts use normal scheduling. The
library starts no pool for an estimate.

```sh
export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=18 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 lab/agent/intervals.py
python3 lab/agent/adapt_inputs.py --jobs 2
python3 lab/agent/adapt_labels.py --jobs 18
python3 lab/agent/adapt_fit.py fit --jobs 18
python3 lab/agent/adapt_screen.py --jobs 18
python3 lab/agent/adapt_mix.py fit --jobs 18
python3 lab/agent/adapt_mix.py screen --jobs 18
python3 lab/agent/adapt_prior.py fit --jobs 18
python3 lab/agent/adapt_prior.py screen --jobs 18
python3 lab/agent/adapt_budget.py screen --jobs 18
python3 lab/agent/adapt_worker.py build
python3 lab/agent/adapt_truth.py --jobs 18
python3 lab/agent/adapt_eval.py score --jobs 5
python3 lab/agent/adapt_domains.py prepare
python3 lab/agent/adapt_domains.py score --jobs 5
python3 -I lab/agent/audit.py --accuracy-only
```

The exported packs stay under `target/climb/cache/agentlab/adapt/fit/packs`.
The first number in `balanced-0.tlp` refers to the GPT-5.5 profile.
Run `python3 lab/agent/adapt_times.py measure` with a live observer
after all development jobs have finished. A `report` pass regenerates
summaries from the saved results. Preserve the original trace files
to check the timings. `audit.py` without `--accuracy-only` includes
those checks on the published aggregates.

## Training with longer multilingual paragraphs

The [plan](LANGUAGE.md) fixes the table before labeling 128 more
issues with two serializers and four more collections. The earlier
Light files also need the pinned XQuAD archive in `target/bench`.
Use the cache described above. The raw replay files stay in `target`.

```sh
python3 lab/agent/language_fit.py build
python3 lab/agent/language_fit.py label --jobs 18
python3 lab/agent/language_fit.py fit --jobs 18
python3 lab/agent/language_screen.py --jobs 18
python3 lab/agent/language_cases.py
python3 lab/agent/language_truth.py --jobs 18
python3 lab/agent/language_eval.py score --jobs 5
python3 lab/agent/language_summary.py --jobs 5
python3 -I lab/agent/audit.py --accuracy-only
```

The two Qwen reference digests agree on the coding replays. The first
TyDi run stopped before scoring because the same equality check failed
on passage counts. They differ on 161 passages. Preserve the coding
check and verify each of the five references separately against both
archived labels where available and full Tocolo. Keep the original
four-profile aggregation, then repeat with all five. Report both for
all seven non-agent collections. This changes no inputs, pack, model,
parameter or acceptance target. The first four columns of each
[reference comparison](results/languages/reference_differences.csv)
identify its collection, group, sample count and Qwen 3.5 total.

For the new results `mixed_pair` uses the variable single-pass sampler,
`mixed_roll` uses the supplied starting count, `mixed_auto` samples it
once and `mixed_scan` reads all bytes. The caps here use this same
mixed fit. The earlier `fit_*` rows retain the prior tool calibration.
Inputs that appear twice are two views of the same issue. Report results
for each view separately.

To exercise the same code in a standalone Rust program, build the
[append example](../../examples/append.rs). Verify intermediate line
counts against the saved whole-turn totals for both formats, three
initializations and all five packs.

```sh
cargo build --example append --release --features experimental --locked --offline
python3 lab/agent/check_append.py --issues 4
```

### How much CPU does development use?

Set the job count to match the host in the development commands above.
A reproducibility check on macOS uses the Rust calibration solver on
the original 18 variants with temporary outputs, then compares each
output and the starting residuals with the frozen files.

```sh
python3 lab/agent/cpu_use.py --jobs 18
```

[The check](cpu_use.py) divides child CPU time, summed over its threads,
by elapsed time. It also samples the process CPU clock at approximately
25 ms intervals and reports the busiest interval of ten consecutive
sample differences spanning at least 240 ms. It uses the outer time
bounds of those reads. This measures concurrency on a development job.
It does not benchmark an estimator, classify an individual thread or
change macOS scheduling.

On this M5 Max with six Super and twelve Performance cores, that replay
used 9.76 CPU-seconds in 1.17 seconds of wall time. It averaged 8.3
cores including the serial input stage and reached about 14.7 over a
short interval. All 19 outputs were identical. The larger
[training sweep](density.py) with `--jobs 18 --observe` used 240.7
CPU-seconds over 20.82 seconds, averaging 11.6 and reaching about 14.
These include time waiting for memory and other activity. Neither
group alone has 14 cores.

The [larger calibration check](tail_fit.py) ran 171 fits including 19
byte-identical controls. With 18 workers it used 1,417.510 CPU-seconds
in 93.671 elapsed seconds. This averages 15.13 cores and reached 16.70
over the busiest sampled interval. This establishes use of both core
types without assigning individual tasks to either group. The figures
are for one development run. Library calls still have no thread pool.
The separate measurement harness admits only quiet, build-free
rotations under the rules above.

## Literal messages and complete training paragraphs

The [final comparison plan](PROSPECT.md) follows up on the earlier
language regressions. The first two stages use the same 14,173
calibration messages from the same 1,166 issues. The last one restores
complete records only from the training partition of the pinned WiLI
archive. It requires `target/experiments/panels/universal/wili-2018.zip`
under the Light data root. No remote data is read by the Rust counter.

```sh
python3 lab/agent/literal_fit.py build
python3 lab/agent/literal_fit.py label --jobs 18
python3 lab/agent/literal_fit.py fit --jobs 18
python3 lab/agent/literal_screen.py --jobs 18
python3 lab/agent/density.py fit --jobs 18
python3 lab/agent/density.py screen --jobs 18
python3 lab/agent/natural_fit.py build
python3 lab/agent/natural_fit.py label --jobs 18
python3 lab/agent/natural_fit.py fit --jobs 18
python3 lab/agent/natural_fit.py screen --jobs 18
```

The [54 training comparisons](PROSPECT.md#what-changed-offline)
select one table per profile. The fitted files are under
`target/climb/cache/agentlab/adapt/literal/natural/tables/` in this
worktree. The five `all4-1-*.tlp` files correspond to profiles 0, 5,
8, 10 and 11 respectively. Check each digest in
[natural_fits.json](natural_fits.json) before local use.

The evaluation requires previous stages, the same third shard, and
the older evaluation corpora under `target/lab/v2`. Use `--key` to run
the label and score steps on one group at a time. For example,
`--key records` selects compact JSON. Frozen manifests are checked
on a second run. Each `report` pass checks and summarizes stored outputs.

```sh
python3 lab/agent/prospect_cases.py
python3 lab/agent/language_truth.py --prospect --jobs 18
python3 lab/agent/language_eval.py score --prospect --jobs 5
python3 lab/agent/language_summary.py --prospect
python3 lab/agent/check_append.py --prospect --issues 128 --jobs 5
python3 -I lab/agent/audit.py --accuracy-only
```

Use the live monitor for `python3 lab/agent/adapt_times.py measure --prospect`.
As with the previous measurement, count each rotation only after checking
the full host trace. Each rotation includes 11 methods. Each method visits
each position in the order once within a profile and operation.

## Withholding the model name

The [model selection experiment](ANCHOR.md) needs the three earlier
shards, frozen tables, the 19 reference tokenizers and a current
copy of the linked Rust crate. Retain all files under `target`.
The new worker reads the raw shared coefficients only through a
private adapter. Such a table has no public family identifier.

```sh
python3 lab/agent/anchor_cases.py inventory
python3 lab/agent/anchor_cases.py select
python3 lab/agent/anchor_truth.py label --jobs 18
python3 lab/agent/anchor_worker.py build
python3 lab/agent/anchor_eval.py score --jobs 18
python3 -I lab/agent/audit.py --accuracy-only
```

The score phase checks the Rust outputs against [separate formulas](anchor_eval.py).
For scaled, scaled with an unthinned prefix, nearest and scaled nearest,
it also checks the original totals after 64 writes per addition. The
`_500` diagnostics measure the impact of a wrong initial count on the
choice or scale. We subtract the extra 500 tokens from recorded totals
so the final errors reflect only the resulting changes in predictions.
The [summary](results/anchor/summary.csv) groups the five previous
profiles, the 14 additional profiles and all 19. Medians are over
profile WAPEs. Larger groups can contain equivalent tokenizers.

## Expanding the fixed recipe to all 19 reference profiles

Use [the same loss and texts](FAMILIES.md). The packed training
examples, the pinned full counter, the prior five packs and the
two earlier evaluations must be available. The development worker
shares the sparse columns across threads and solves the 19 outputs
separately. The [training program](family_fit.py) combines the
original Rust input and optimization code with [a new entry point](family_fit.rs).
It verifies the bytes of the five earlier packs.

```sh
python3 lab/agent/family_labels.py label --jobs 18
python3 lab/agent/family_labels.py controls --jobs 12
python3 lab/agent/family_fit.py fit --jobs 18
python3 lab/agent/family_truth.py label --jobs 18
python3 lab/agent/family_eval.py score --jobs 6
cargo build --release --locked --offline --features experimental --example pair128 --example append
python3 lab/agent/family_eval.py examples --jobs 18
python3 -I lab/agent/audit.py --accuracy-only
```

For developer CPU diagnostics on macOS, add `--observe` to the fit
command. It reads the process CPU meter used above. Run the reference
label phase on `--part long` and `--part other` separately if
necessary. For a partial evaluation supply `--key` plus a collection
name to `family_eval.py score`. Regenerate aggregates by running
`family_eval.py report` with all the outputs present. The profile summaries keep repeated
encodings. The [subgroup report](results/families/groups.csv) uses the
frozen group names and row order. The final portable check verifies
the sums and the profile, collection and group sizes.

Three training rows under bare Qwen 3.5 differ from the full counter
because the reference JSON lacks added audio markers. The controls
step separately registers the seven strings used by the pinned full
counter and checks that those differences disappear. Leave the original
training labels unchanged to reproduce the previous five packs.

The 19 local tables are
`target/climb/cache/agentlab/families/all4-1-<profile>.tlp`.
Each has an entry in [the digest manifest](family_fit.json).
The [training check](results/families/training.csv) identifies
profile numbers and tokenizer names. Verify the digest of the file
used in your experiment. Pass the path directly to the same
[append example](../../examples/append.rs). There is no runtime
training dependency or need for the other 18 packs.

## Frozen search inputs

Use [the selected shard](search_cases.json) from
[OpenSeeker](https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data).
Verify the recorded size and SHA-256 before parsing. Place it at
`target/climb/cache/agentlab/search/seeker-6.parquet`. Only the text
in the messages is used. Do not run tools or commands from any data.
Keep all the previous training, profile and Rust worker checks in place.

```sh
python3 lab/agent/search_cases.py inventory
python3 lab/agent/search_cases.py select
python3 lab/agent/search_truth.py label --jobs 18
python3 lab/agent/search_eval.py score --jobs 6
python3 -I lab/agent/audit.py --accuracy-only
```

Use `--key records` and `--key plain` on the labeling and scoring
commands for separate phases. Each step checks previous hashes.
Regenerate the reports with `search_truth.py check` and
`search_eval.py report`. The [target counts](search_truth.json) are
frozen separately from [the estimates](search_predictions.json).

## Check whether calibration can reduce large undercounts

The [plan](TAIL.md) separates counts for training, earlier development
results and the new evaluation. Download the five
[versioned input files](tail_sources.json) to
`target/climb/cache/agentlab/risk/<name>.parquet`, matching each name
field exactly. The reader verifies the byte length and checksum.
Keep the [earlier search shard](search_cases.json) in place.
The new training examples come only from
[CSAbstruct](https://huggingface.co/datasets/allenai/csabstruct) and
[CMRC 2018](https://huggingface.co/datasets/hfl/cmrc2018) training
splits. The latter's validation and test inputs and the
[ACL abstracts](https://huggingface.co/datasets/ymoslem/acl-abstracts)
are used for evaluation only.

```sh
python3 lab/agent/tail_inputs.py stage
python3 lab/agent/tail_inputs.py reserve
python3 lab/agent/tail_labels.py label --jobs 18
python3 lab/agent/tail_fit.py fit --jobs 18
python3 lab/agent/tail_screen.py score --jobs 18
python3 lab/agent/tail_labels.py label --test --jobs 18
python3 lab/agent/tail_eval.py score --jobs 6
python3 -I lab/agent/audit.py --accuracy-only
```

Add `--observe` to the fit for the macOS CPU diagnostic. The fit
reuses the 19-profile design and performs 171 optimizations. The
`w` number is the weight on added texts and `b` is the multiplier
on underestimates identified by the earlier fit on training rows.
`w0-b1` reproduces `all4-1`. The [selection file](tail_choice.json)
records whether any candidate met the development criteria. The
[final test](results/tail/summary.csv) includes the choice even
when it failed those criteria.

Use `--key cmrc`, `--key acl`, `--key records` and `--key plain` with
`tail_labels.py label --test` for separate phases. Each of the two
search runs assigns small batches of questions to workers so the
slower tokenizers can use multiple cores without splitting a request.
Reproduce the reports with `tail_screen.py report` and
`tail_eval.py report`. Raw text and research tables stay local.

## Replay past prompt counts

With both search studies and the earlier agent outputs available,
run `python3 lab/agent/feedback.py check`. This builds the
[standalone Rust arithmetic](feedback.rs) and its unit tests. It
passes estimated and reported counts in time order and checks each
prediction against the [vectorized calculation](feedback.py). Run
`python3 lab/agent/feedback.py report` to repeat the calculation using
the existing binary. The [protocol](FEEDBACK.md) uses only earlier
counts to adjust a turn. The budget replay assumes the prior total
is known exactly with every report, or after the first two turns
for `freeze2`. Only the diagnostic stress tests alter the reported
growth used for correction. They have no budget claims.

## Screen by remaining space

After the [feedback replay](FEEDBACK.md) and all 19 packs are present,
run `python3 lab/agent/headroom.py check --jobs 18`. This builds a
separate executable against the experimental library, checks integer
boundaries and replays every candidate with a fresh previous count.
Use `report` to repeat the checks with the existing executable.
[The decision rules](HEADROOM.md) use the reported prior count directly.
The same histories across formats, budgets and profiles contribute
separate correlated decisions. The [window counts](results/headroom/windows.csv)
are widths of intervals of remaining tokens. In particular, `danger`
counts additions with a nonempty unsafe interval, and `unsafe_slots`
sums the widths of those intervals.

## Test whether smaller samples transfer

Run `python3 lab/agent/fixed_transfer.py score --jobs 18` after the
[remaining space experiment](HEADROOM.md). The original private Rust
worker, with the same 19 family packs, processes the full final request
for each original, 1 KiB, 2 KiB and 4 KiB policy. The variable sampler
must reproduce every earlier final answer. The fixed samples must
reproduce the earlier five-profile coding answers too. Repeat with
`report` to recreate [the summaries](results/fixed/summary.csv)
without rerunning the worker. See the [transfer test](DECISIONS.md#could-we-use-a-fixed-sample-for-large-requests).

## Measure a yes or no decision

Run the [decision replay](DECISIONS.md) after the remaining-space
check, with both full Tocolo and the original Light crate available
in the isolated environment. The [Rust caller](decision.rs) records
whether it called Light, checked the whole request or checked just
the addition. The low bit is the fit decision. All four bits must
match [the independent calculation](decision.py) on every call.

```sh
python3 lab/agent/decision.py build
python3 lab/agent/decision.py prepare --jobs 18
python3 lab/agent/decision.py check
python3 lab/agent/decision_times.py measure
```

The untimed check verifies 73,469 decisions over 11 methods. See
[decisions by path](results/decisions/paths.csv). An output may agree
with the expected behavior of a policy while missing an actual
crossing. The `missed` and `false_alarm` columns compare each policy
with exact labels. Only the stream prepares a real initial state.
Other methods receive the previous raw count before every turn.
Keep the same [observer and CPU settings](#timing) for the last
command. Use `report` with both scripts to regenerate the CSVs.
The worker verifies every path again on every timed rotation.

## Check the sparse stream on the final scores

After the [sparse worker](residual_worker.py) and all four agent panels
are available, run `python3 lab/agent/sparse_transfer.py --jobs 18`.
This is a [transfer check](SPARSE.md) on previously labelled inputs.
It replays the same rolling calls with the frozen `all4-1` coefficients
and checks all end-of-turn counts against an independent integer
calculation. It creates the private packed tables and inputs in a
temporary directory. It does not change the input packs or the library.

## Join accuracy with the actual timing inputs

After running the individual timing and accuracy reports above, run

```sh
python3 lab/agent/matched.py
python3 -I lab/agent/audit.py
```

The first command reads the local replays and joins all 660 method,
profile and operation combinations to the [same histories](results/matched.csv).
This number counts method summaries. Several methods participate in
each rotation and each combination is measured repeatedly. Use
`ns_per_write` for one streamed piece and `ns` for the cost of
the complete turn. The linked study groups every 64 intermediate writes
when computing accuracy for the fragmented case. The yes/no decision
study has separate ground truth and its own [costs](results/decisions/times.csv).

The second command needs only Python's standard library and the
committed records. It checks summaries, coverage, timing ratios and the
load thresholds without access to the local corpora or binaries.
Use `--accuracy-only` to skip the timing reports. The probe logs
used to independently check CPU coverage stay on the measurement Mac.

## Repeat the grouped reads on agent requests

Use this [separate comparison](ARRIVAL.md) after all `all4-1`
packs and the final search data are in place. Run the build and
verification separately from the measurements. The original worker
uses a private export of the scoring code, with an independent check
against every reference count and the earlier final estimates.

```sh
python3 lab/agent/arrival.py build --jobs 18
python3 lab/agent/arrival.py prepare --jobs 4
python3 lab/agent/arrival.py measure
python3 lab/agent/arrival.py check --jobs 4
python3 lab/agent/arrival.py report
python3 -I lab/agent/audit.py
```

The [timing table](results/arrival/arrival_first.csv) records the
number of first traversals in `first_reps`. Only `bytes4` needed
repetition to clear the clock resolution. The portable audit checks
the fixed conditions for the two proposed read-order switches.
`endpoints` names the unconditional early reads of both ends. The
other name `edges` is used for the array of group boundaries in this
private benchmark.

## Test the read order in the Rust library

[STAGED.md](STAGED.md) specifies a separate test of the unconditional
copy. Run it with the [Rust worker](staging.rs) and [driver](staging.py)
at `98ae655`. Return to the current research revision for the last
command, the portable audit. Reproduce earlier workers at `5937e5b`, before changing
the read order. Keep the Git history available. The build reconstructs
the old crate at `b5f41be` as a second path dependency and links both
implementations with the same compiler settings. The two use the same
`all4-1` packs and run in separate processes for measurement.

Prepare the fixed 19-profile packs, final agent counts and the
[cache study size inputs](../cache/scale_inputs.json) first. As in
the earlier comparisons, keep the observer running. Finish compilation
and output validation before collecting timings.

```sh
python3 lab/agent/staging.py build
python3 lab/agent/staging.py prepare --jobs 18
python3 lab/agent/staging.py measure
python3 lab/agent/staging.py check --jobs 18
python3 lab/agent/staging.py report
python3 -I lab/agent/audit.py
```

`prepare` runs both versions on every input. [Parity](results/staging/parity.csv)
records hashes of the resulting counts by profile. `check` verifies
the saved files, reference totals and pinned build. `measure` alternates
which version goes first. The [paired medians](results/staging/times.csv)
include first, second, third, post-pressure and repeat passes. Times
and process energy are per request except for setup. The quiet subset
requires three or more complete pairs with background CPU use of at
most 10%. The portable audit checks the decisions against the fixed
criteria and the [observer limits](results/staging/guard.csv).

### Repeat with scaled sample positions

Use the same commands at `8995699` to test the
[revised key and offset layout](SCALED.md). The command names
stay the same. Each revision uses a different working folder and
output directory so the original reports are preserved. At this
revision `check` runs both counting paths in the same binary again and
compares all metadata and counts. Use the current version of
`audit.py` after the timing files have been regenerated. It applies
both studies' criteria. Compare these [paired costs](results/scaled/times.csv)
to each other. Compare the ratio of instructions per call to the one
from the historical test on the same size controls. The
[order split](results/scaled/order.csv) uses eight rotations with
the original first and eight with the candidate first.

### Check the effect of launch order

The [identical-code test](PLACEBO.md) uses the earlier `scaled-worker`
without any rebuild. Keep its manifest, executable, input files,
expected outputs and the four packs from the preceding study. Both
fresh processes run its `before` method. The [paired medians](results/placebo/pairs.csv)
label the columns by process identity and first label. For example,
`b_a` is the median for B when A ran first. `b_both` is the median for B
regardless of order. `first` and `second` ignore the labels.

```sh
python3 lab/agent/placebo.py check
python3 lab/agent/placebo.py measure
python3 lab/agent/placebo.py report
python3 -I lab/agent/audit.py
```

## Verify the final-request comparison

[REQUEST.md](REQUEST.md) uses the retained Rust counter, the archived
Tocolo 2.1 and Tokenizers 1.0.0. Prepare the four tokenizer files
and independent counts from the preceding agent studies, the
`all4-1` packs for each profile and the earlier benchmark packs
for the full and compact workers. Use the original checked-out Light
sources at `a7e15b8` for these measurements. Keep the raw trajectories
and per-request records local. The generated route list under
`target/` contains local absolute paths to the tokenizer files.

```sh
CARGO_BUILD_JOBS=18 python3 lab/agent/request.py build
python3 lab/agent/request.py prepare --jobs 4
python3 lab/agent/request.py check --jobs 4
python3 lab/agent/request.py first
python3 lab/agent/request.py single
python3 lab/agent/request.py report
python3 -I lab/agent/audit.py
```

Use the same CPU observer and environment as the other studies.
If the older calibration worker predates the extra scalar tests
in `pair128.rs`, run `python3 lab/agent/adapt_worker.py build` to
refresh its local source copy. On the test Mac the release worker
was byte-identical after rebuilding.
Do the final portable audit on the revision containing the published
summaries. `prepare` is the phase that runs all six methods, two
independent exact checks and the additional comparisons to the saved
agent answers. `check` verifies those files and their hashes. Each
timed process also returns its estimates for a separate check.

[Accuracy](results/request/accuracy.csv) contains 72 comparisons.
[First passes](results/request/request_first.csv) lists the ratios
of regular Tocolo cost to each method's cost. [Single calls](results/request/request_isolated.csv)
give the distribution across 32 requests under each memory condition.
[Wins](results/request/wins.csv) describes paired comparisons of those
individual requests. Each process gets its own counter. Only the
byte-length baseline uses a batch of 1,024 traversals to make its cost
visible. The [host summary](results/request/guard.csv) covers both
schedules. The [sensitivity check](results/request/sensitivity.csv)
applies the additional 10% load ceiling to the first-pass schedule.
