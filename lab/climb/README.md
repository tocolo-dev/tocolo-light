# Rust token estimation experiments

This directory contains research on top of the v3 work at `c63ca0c`. The shipped modes, model IDs and bindings are unchanged. [PROTOCOL.md](PROTOCOL.md) specifies the primary comparison. The data and tokenizers live under ignored target directories.

## What is runnable in the library

Enable the `experimental` feature on the Rust library. It includes v3. The library stays offline, safe Rust and allocation-free on the counting path.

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

## Replay on the development machine

The benchmark needs two separate checkouts. The Light data checkout contains the original calibration, source archives, tokenizer caches and v2 policy lab. The experimental worktree contains this directory and a read-only export of full Tocolo under `target/reference`. The review cache is the previous review replay with its `policies`, `fresh`, `edit_holdout`, `block_edits` and `results` directories. The replay source and instructions are also in the prior local review bundle. Never build, test, or change the full project in place for these comparisons.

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
python3 lab/climb/labels.py validate
python3 lab/climb/labels.py sizes
python3 lab/climb/labels.py sealed
python3 lab/climb/applications.py validate
python3 lab/climb/accuracy.py
```

The sealed sets now belong to this comparison. Future model selection using these results makes them validation data. Use new source IDs for any subsequent final evaluation. Input hashes and policy names are checked before resuming a run. Use a fresh experiment directory when changing code or data.

### Timing without competing builds

Run the observer from this worktree in a separate terminal. Use a fresh name for each trace. It only writes aggregate load and process counts. It makes no scheduling or power changes. The example below stops after three hours or when its matching stop file appears.

```sh
export MONITOR=load3
python3 -I -B lab/climb/quiet.py watch "target/climb/$MONITOR.jsonl" 10800
```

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
python3 lab/climb/timings.py
touch "target/climb/$MONITOR.stop"
```

The process-level medians include every worker thread. The macOS task energy counter is an operating system estimate, in nanojoules. The lab converts it to microjoules per operation. It does not measure whole-device power or subtract a guessed wattage. One microjoule per call corresponds to one joule per million calls. Binding overhead, string conversion, inference and network traffic are outside these Rust measurements.
