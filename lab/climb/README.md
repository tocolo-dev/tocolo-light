# Rust token estimation experiments

This directory contains research on top of the v3 work at `c63ca0c`. Existing default modes, model IDs and bindings are unchanged. [PROTOCOL.md](PROTOCOL.md) specifies the primary comparison. [The decision report](../../docs/release-assessment.md) interprets the findings. The data and tokenizers live under ignored target directories.

Run `python3 lab/climb/audit.py` from a fresh checkout with Python 3.10 or newer to verify the committed aggregate arithmetic, measured load limits and matched time and energy ratios. This uses only the standard library. Reproducing the underlying observations requires the local data and observer trace described below.

For a small, offline demo that only needs this checkout, run `cargo run --release --locked --offline --example corpus_total`. This [example](../../examples/corpus_total.rs) uses existing v3 estimates and looks up the exact counts of a sample from a fixture. Its two-pass sampler keeps a fixed number of counters and performs no heap allocation inside the estimation routine. It targets the same sampling distribution as the [bulk experiment](aggregate.md), with a different selection algorithm and random sequence. The example itself is outside the timing results.

## What is runnable in the library

Enable the `experimental` feature on the Rust library. It includes v3. The library stays offline, safe Rust and allocation-free on the counting path.

- `experimental::Segmented::from_weights(&bytes)` borrows one immutable, locally prepared Light coefficient pack. The [example](../../examples/segmented.rs) reads a UTF-8 string from standard input. In a persistent process load the bytes once, check the [pack digest](segment_packs.json) and confirm `profile()` matches your tokenizer before reusing `estimate(text)`. The constructor validates the format and family ID. It cannot detect arbitrary changes to a coefficient.
- `Fragment::averaged_tokens()` uses both existing sums in a prepared fragment. An odd-byte edit normally switches the alignment of the entire suffix. Averaging removes that switch. No change to the serialized fragment is necessary.
- `Estimator::editable(text)` returns a summary of at most 64 bytes. Local repeated text corrections can cross a join. The summary contains small pieces of original data at both ends. Treat these as sensitive if the source is sensitive.
- `Editable::anchor(raw_count)` stores an offset from one known document. For alternatives at a fixed gap, use `Estimator::edit_site(left, old, right, raw_count)` to skip preprocessing the rest of the document. In both cases supply the exact count of the original raw text under the same tokenizer. Never include chat or media overhead. Every estimate refers back to the original. Recount a final revision, especially when a limit matters.
- `experimental::Specialized::new(profile, storage)` prepares an optional 18.25 MiB caller-owned buffer for a frequently reused profile. It trades startup work and memory for fewer table accesses. It uses a distinct estimator, with quantized contributions, two alignments on short strings and extra corrections on half the sampled blocks of long strings. Counts can differ from v3 Selective.

```rust
use tocolo_light::v3::Estimator;

let counter = Estimator::new("gpt-5.5").unwrap();
let before = counter.editable("Hello world");
let revised = counter.editable("Hello there");
// The original raw text "Hello world" has two o200k tokens.
let anchor = before.anchor(2).unwrap();
let from_summary = anchor.estimate(&revised).unwrap();
let gap = counter.edit_site("Hello ", "world", "", 2).unwrap();
let local = gap.replace("there").unwrap();
assert_eq!(from_summary.tokens, local.tokens);
assert_eq!(local.quality, "estimate");
```

## What stays in the lab

[The indexed experiment](indexed.rs) reads a pre-existing three-byte score and a learned correction. Its address combines a four-byte bucket with the low four bits of the preceding byte. Both addresses can be calculated independently. The five-byte version needs two 16 MiB tables per active family. The current loader also reads the inherited four-byte prior in its 17 MiB input. The six-byte control uses an additional tagged lookup. The worker loads all controls together, so its resident memory is not a measure of a minimal deployment.

[The fit](neighborhood.py) uses 894,014 calibration rows. Both alignments are training examples. The second skips the initial boundary and targets one fewer token. A bucket with fewer than three observations inherits the four-byte prior. For the other buckets, a smoothed boundary estimate initializes a regularized count regression. Quantization folds the prior and the adjustment into one signed byte. Re-running these steps requires private local training inputs. The library itself requires none of them.

The primary `five` policy uses both alignments through 128 bytes and one thereafter. It scores up to 4, 8 or 16 KiB in evenly spread 32-byte blocks with deterministic offsets. `single` always uses one alignment. `fivewide` uses 64-byte blocks, and `five64` also reduces the short cutoff to 64 bytes. `six` uses the prior detailed scores. `hybrid` uses the detailed scores on unsampled strings and Specialized on long strings. `precise` instead uses v3 Balanced on long strings. `sprint` pairs the five-byte policy with Specialized. None of these lab names are binding modes.

## Running Segmented locally

After preparing the packs on the development machine, try the o200k family with this command from the repository root.

```sh
printf '%s' 'Count these words once.' | cargo run --release --locked --offline --features experimental --example segmented -- target/climb/packs/o200k.tlw
```

This produces an estimate of five raw tokens. The example includes startup and file I/O. The warm timing tests call the borrowed Rust counter directly. Each version-one file contains an eight-byte header and 36 MiB of Light coefficients. A fresh checkout has no packs or private calibration data. The default library and the `corpus_total` example have no external pack requirement.

## Replay on the development machine

The benchmark needs two separate checkouts. The Light data checkout contains the original calibration, source archives, tokenizer caches and v2 policy lab. The experimental worktree contains this directory and a read-only export of full Tocolo under `target/reference`. The review cache is the previous review replay with its `policies`, `fresh`, `edit_holdout`, `block_edits` and `results` directories. The replay source and instructions are also in the prior local review bundle. Never build, test, or change the full project in place for these comparisons.

Use a clean archive of full Tocolo at `727ecc034567bf57aceb989735b300f9329d9856`. The builder checks a digest over the names and contents of all 675 files. Replaying these comparisons requires the Light Git history through `b505521`. Revision `5c4fcc5` supplies the two original tagged lookups. The supplementary worker tests them against the current packed Six and the packed Specialized from `b505521`, checking equal integer outputs before timing. The Rust library keeps the earlier Specialized implementation.

Use an environment with the same Python packages as the v3 lab, plus tiktoken, tokenizers, pyarrow and psutil. Keep the data checkout's lab on PYTHONPATH for the cached input modules. The learner explicitly imports this branch's v3 fitting code. The experiment is offline. Requirements for the task energy measurements are macOS, Apple silicon, local command-line tools and permission to read the child process counters.

```sh
export TOCOLO_LIGHT_DATA="$HOME/Downloads/tocolo-light"
export REVIEW_CACHE="$TOCOLO_LIGHT_DATA/target/review-check-20261219"
export PYTHONPATH="$TOCOLO_LIGHT_DATA/lab:$PYTHONPATH"
export CARGO_NET_OFFLINE=true TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 lab/climb/periods.py --check
python3 lab/climb/neighborhood.py 0 1 5 7 8 9 10 11 12 13 14 15 16 18 19 20 21 22 25
python3 lab/climb/build.py
python3 lab/climb/batch.py build
python3 lab/climb/scenes.py
python3 lab/climb/reserve.py
python3 lab/climb/replication_inputs.py
python3 lab/climb/short_inputs.py
python3 lab/climb/context_inputs.py
python3 lab/climb/labels.py validate
python3 lab/climb/labels.py sizes
python3 lab/climb/labels.py sealed
python3 lab/climb/applications.py validate
python3 lab/climb/accuracy.py
python3 lab/climb/segment_fit.py
python3 lab/climb/pack.py
python3 lab/climb/alternatives.py build
python3 lab/climb/replication.py build
python3 lab/climb/short.py
python3 lab/climb/isolated.py build
python3 lab/climb/contexts.py build
python3 lab/climb/corpus.py build
python3 lab/climb/corpus.py build --controls
python3 lab/climb/alternatives.py verify
python3 lab/climb/corpus.py analyze
python3 lab/climb/corpus.py analyze --controls
python3 lab/climb/subsets.py
python3 lab/climb/replication.py verify
python3 lab/climb/short_check.py
python3 lab/climb/short_test.py verify
python3 lab/climb/short_test.py agnostic
python3 lab/climb/contexts.py verify
```

The sealed sets now belong to this comparison. Future model selection using these results makes them validation data. Use new source IDs for any subsequent final evaluation. Input hashes and policy names are checked before resuming a run. Use a fresh experiment directory when changing code or data.

### Timing without competing builds

Run the observer from this worktree in a separate terminal. Use a fresh name for each trace. It only writes aggregate load and process counts. It makes no scheduling or power changes. The example below stops after three hours or when its matching stop file appears.

```sh
export MONITOR=load3
python3 -I -B lab/climb/quiet.py watch "target/climb/$MONITOR.jsonl" 10800
```

For a longer campaign, restart the observer with a fresh name after the previous observer has exited. In the measurement shell set `MONITOR` to the new name and `MONITOR_HISTORY` to the comma-separated earlier names in chronological order, for example `load3`. Use the same machine and boot. A new trial must pass the live guard using only the new trace. The reporter checks the original observations on both sides of any break and rejects overlap, invalid ordering and gaps inside a trial.

Run these commands sequentially after **all** local fitting and build steps have finished. The checks reject stale or incomplete coverage, any observed compiler or other Tocolo test process, a start with more than 15% host CPU use over the previous three seconds, or estimated background load above 18% during a trial. The monitor subtracts CPU time observed for the benchmark process itself at consecutive samples. This matters for the full counter's internal parallel workers. Shorter activity between observations can escape detection. A rejected trial contributes no rounds. After six consecutive discards, inspect the host and resume when conditions improve.

```sh
export MONITOR=load3
python3 lab/climb/test_quiet.py
for stage in profiles curve serial compare activation sealed
do
    python3 lab/climb/measure.py "$stage" || break
done
python3 lab/climb/applications.py applications
python3 lab/climb/applications.py sites
for workers in default one four
do
    python3 lab/climb/batch.py "$workers" || break
done
python3 lab/climb/corpus.py time
python3 lab/climb/alternatives.py time
python3 lab/climb/replication.py time
python3 lab/climb/corpus.py time --controls
python3 lab/climb/short_test.py time
python3 lab/climb/contexts.py time
python3 lab/climb/timings.py --followups --replication --controls --short --contexts
python3 lab/climb/paired.py
python3 lab/climb/sensitivity.py
python3 lab/climb/clear.py time
python3 lab/climb/isolated.py time
python3 lab/climb/passes.py time
python3 lab/climb/audit.py
touch "target/climb/$MONITOR.stop"
```

The primary results can be rebuilt with `timings.py` alone. Add `--followups` for the supplementary tests, `--replication` for the independent repeat and `--controls` for the parallel total comparison. Each accepted trial is checked again against the local trace. Only aggregates and hashes go into Git. The reported discard count sums retries that led to accepted groups. Abandoned attempts, such as an interrupted timing session, are separate.

### Reading the files

- [Three passes](results/passes.csv) compares the first sweep over each group with two immediate repeats without interleaving methods or timing individual calls. The [worker](../metered.rs) is the same as the original short test. Each of the three methods leads once across three processes. A fresh process constructs all counters and reads the inputs before the first sweep. Counts are verified afterward. Review the [CPU log](results/passes_monitor.csv) or run `python3 lab/climb/passes.py report` to replay these results offline.
- [The independent timing repeat](results/clear.csv) compares only full and Segmented with a fresh process per workload and model, requiring the previous 30 seconds to be clear of observed compilers and test processes. Five randomized rounds are reported separately from the original medians. To replay this summary from the trace run `python3 lab/climb/clear.py report`.
- [The long-context follow-up](contexts.md) uses complete documents. Add `--contexts` to include these times. See the [pooled results](results/contexts.csv), [profiles](results/contexts_families.csv), [sources](results/contexts_sources.csv), [intervals](results/contexts_uncertainty.json) and [tails](results/contexts_tails.csv). The per-profile tests use tokenizer labels from local independent reference implementations.
- [A model-free lower bound](results/short_agnostic.csv) gives the best possible weighted error if all tested profiles must get one common answer per string. The separate count of strings without a common answer within 5% considers integer responses and each profile individually. [Threshold checks](results/screen.csv) include the new short workloads as a diagnostic.
- [The CPU sensitivity check](sensitivity.py) leaves the original timing rows intact. The [process results](results/short_processes.csv) and [alternative summaries](results/short_sensitivity.csv) show what happens after requiring 30 preceding seconds with no observed builders or tests. The strict subset also caps peak background use at 15% throughout those 30 seconds and the measurement. Missing comparisons stay blank. The [campaign overview](results/short_campaign.json) includes the busy periods during which the observer was waiting or rejecting work.
- [Individual calls](results/isolated.csv) are a separate diagnostic on the 1,152 mixed inputs. The [worker](isolated.rs) times each counter on each string once per process. It alternates the method order and reads one integer every 64 bytes of an unrelated 8 MiB buffer in one condition. The reads happen outside the timers. The [audit](results/isolated_monitor.csv) applies the standard checks and requires 30 preceding seconds without builds or tests. Run `python3 lab/climb/isolated.py report` to recompute these rows from the local trace after timing. Each column is the median across three process statistics. Time includes the per-call clock overhead. The byte-length baseline helps show the timer resolution. Do not use this diagnostic to estimate the energy of a single count.
- [The third evaluation](short_protocol.md) checks Segmented on 9,151 additional texts. Read the [pooled results](results/short.csv), [per-profile results](results/short_families.csv), [individual misses](results/short_tails.csv), [source and language breakdown](results/short_sources.csv) and [paired intervals](results/short_uncertainty.json). In the `short` timing stage, `segmented` is the actual Rust API and `regular` is exact Tocolo. Add `--short` to the timing report for this study and [time to first count](results/first_count.csv).
- [The independent repeat](replication.md) evaluates a frozen short-text rule on 5,139 different texts. The [pooled results](results/repeat.csv), [per-profile results](results/repeat_families.csv), [extreme errors](results/repeat_tails.csv) and [intervals](results/repeat_uncertainty.json) use the name `tier` for packed Six through 128 bytes and Five on longer text. The `replication` timing rows use the packed implementation of Six.
- [Paired comparisons](results/paired.csv) match workload, profile and timed method. A ratio above 1 means the method used less time or energy than full Tocolo. `profiles` and `sealed` use the original worker. `alternatives` uses the second worker. Compare methods within a stage. `sel` means v3 Selective, `selective` means the earlier lab implementation and `full` means Light's full-scan estimate. Only `regular` denotes full Tocolo.
- [Workload timings](results/timings.csv) include batch throughput per input, edit timings per revision, and stream timings per complete message. The `one`, `four` and `default` stages specify Rayon pools. A suffix on a batch group is its batch size. On a screening group it is the token limit.
- [Sampling and routing](results/alternatives.csv) report both the error on the entire workload and the error on the subset actually estimated. `short_*` sends up to 128 bytes to full Tocolo, and `first_kib` sends up to 1,024. `sample256` uses four 64-byte windows and `sample1024` uses eight 128-byte windows. `adaptive` starts with four 128-byte windows and allows 32, targeting 5% nominal half-width. All three retain Tocolo's 25% maximum sample fraction and fallback rules.
- [Aggregate estimates](results/corpus.csv) compare predicted **totals**, with signed errors and percentiles of the absolute errors. Accuracy on totals does not imply accuracy on any particular document.
- [Parallel alternatives](results/controls.csv) include direct sums of full Tocolo sample estimates, plus an exact sample calibrated using Light Universal or a Unicode scalar count. The `sampled` column counts only extra documents used to calibrate a ratio. Exact fallbacks within the full sampler are recorded in [the sampler comparison](results/alternatives.csv). The [subset diagnostic](results/subsets.csv) varies batch size or selects just one source. See [the design](aggregate.md) for population and weighting details.

The process-level medians include every worker thread. The macOS task energy counter is an operating system estimate, in nanojoules. The lab converts it to microjoules per operation. It does not measure whole-device power or subtract a guessed wattage. One microjoule per call corresponds to one joule per million calls. Binding overhead, string conversion, inference and network traffic are outside these Rust measurements.
