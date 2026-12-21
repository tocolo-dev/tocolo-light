# First-pass lab

Read [the findings](../../docs/first-pass.md) first. The [fifth draw](PROTOCOL.md)
tests Compact. The [sixth draw](FOLLOWUP.md) evaluates a faster long path.
The [seventh draw](STANDALONE.md) tests five stand-alone scorers and
an exact fallback with real token caps. The [eighth draw](BALANCE.md)
tests recalibration and smaller samples in the integrated Pair128 scorer.
Two further diagnostics compare [equivalent Rust loads](STANDALONE.md#do-we-still-need-wide-loads)
and [sampling across input sizes](SCALE.md) with full Tocolo.
The [sparse input study](GATHER.md) tests four ways of fetching
the same sampled bytes in a different order.
All local counters are for raw UTF-8 text. None is a billing or request-format
estimator. Only one family needs to be resident at a time.

## Try the Rust counter

For 128 KiB per family, see the [Pair128 example](#a-single-small-scorer-per-profile).
The instructions below cover Compact, the larger counter.

Use a locally generated pack from a trusted source. The file name alone
does not identify the family. The loader validates the header and size
but does not authenticate scores. Check the digest against
[compact_packs.json](compact_packs.json). These commands are for the
development machine at the repository root.

```sh
shasum -a 256 target/climb/cache/packs/o200k.tlc
printf '%s' 'Count these words once.' | cargo run --release --offline --locked \
  --features experimental --example compact -- target/climb/cache/packs/o200k.tlc
```

For a service, read the pack once and retain it. An application supporting a
fixed family can embed its own pack at build time.

```rust
use tocolo_light::v3::experimental::Compact;

let data = include_bytes!("o200k.tlc");
let counter = Compact::from_weights(data).expect("checked pack");
let estimate = counter.estimate("Count these words once.");
assert_eq!(estimate.family.name(), "o200k");
assert_eq!(estimate.tokens, counter.tokens("Count these words once."));
```

The example needs a local file beside the application's source. No coefficient
pack is distributed in the repository. The existing v3 and v2 paths work
without experimental files. The [standard-library audit](audit.py) also works
on a checkout without artifacts.

```sh
python3 -I lab/cache/audit.py
```

## What a pack contains

The header is `TLC2`, one stable profile ID and three zero bytes. The body is
64 KiB of unsigned pair scores, 1 MiB of signed corrections and 1 MiB of
little-endian 64-bit buckets. No token IDs or vocabulary files are stored.
[The scorer](../../src/v3/compact.rs) borrows the bytes and does not allocate.
[Segmented](../../src/v3/segmented.rs) provides shared traversal, run
handling, sampling and metadata.

A five-byte window spans positions −2 through +2 around the first of two
candidate token starts. Lookup one uses the preceding and current byte.
Lookup two multiplies the little-endian five-byte key by a constant and takes
the top 20 bits. Both addresses can be computed independently. Add the two
values, subtract the pair bias of 64 and accumulate in units of 1/64 token.
Round once, after combining all contributions.

Through 128 bytes, scan ASCII spaces eight bytes at a time. Keep a space
with the following segment. A segment up to 16 bytes uses the first and last
eight bytes and its length to select a bucket. Compare three 17-bit tags in
one word. Each match carries a four-bit count. A zero count means unknown.
On a miss, average the two alignments of the byte scorer with true neighboring
context. The lookup can collide. Above 128 bytes, use one alignment, with
bounded sampling in 32-byte blocks on large inputs.

## Replaying the study

Use the [earlier lab setup](../climb/README.md#replay-on-the-development-machine),
including the separate data checkout, review cache, pinned full Tocolo export,
earlier input manifests, Segmented packs, verified labels and offline Python
and Rust dependencies. Keep the working checkout of full Tocolo untouched.
All commands below run from this Light worktree. They require Git history
through 78d31b7. The separate data and full tokenizer assets are needed only
for the lab. Never run scripts on received text or source archives as code.

```sh
export PYTHONPATH="$PWD/lab/cache:$PWD/lab/climb:$TOCOLO_LIGHT_DATA/lab:$PYTHONPATH"
export TIKTOKEN_CACHE_DIR="$TOCOLO_LIGHT_DATA/target/tools/tiktoken-cache"
export CARGO_BUILD_JOBS=1 CARGO_NET_OFFLINE=true TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
c=lab/cache
python3 "$c/fresh.py"
python3 "$c/transfer.py"
python3 "$c/stand_inputs.py"
python3 "$c/balance_inputs.py"
```

### Fit only the calibration data

The fitting code uses the same eight approved splits as v3. Training sees
894,014 texts, 95,138,739 overlapping positions and 12,456,179 segments.
The signed corrections start at a smoothed conditional residual. Regularized
least squares then improves whole-count predictions. On short training
examples the loss gives credit for errors that cancel between alignments.
The three calls use fixed batches of profiles for float32 reproducibility.

```sh
python3 "$c/prep.py"
python3 "$c/tiny_fit.py" ranked p16+d20 --ids 0 5 8 11 13 16 25 --steps 26 --agreement 0.08
python3 "$c/tiny_fit.py" ranked p16+d20 --ids 1 7 9 10 12 14 --steps 26 --agreement 0.08
python3 "$c/tiny_fit.py" ranked p16+d20 --ids 15 18 19 20 21 22 --steps 26 --agreement 0.08
python3 "$c/book_fit.py" --bits 17 18 19 20 --ways 4
python3 "$c/totals.py" ranked
python3 "$c/taglab.py" build
python3 "$c/weights.py"
python3 "$c/weights.py" --check
```

The assembler checks fitted scores against the frozen hashes before writing
the files. The final command verifies those files. Keep any intentional new parameters
and experiments separate from frozen results.

Aligned segment counts require at least 90% agreement. The prior for records
without aligned starts comes from the pinned earlier calibration. For
Mistral Legacy there are only totals. `totals.py` regresses the remaining
count error on segment occurrence counts. The table uses rounded values for
segments seen at least twice. In development, 17-bit fingerprints retained
more useful matches than 28-bit tags at the same size, while producing fewer
wrong matches than 12-bit tags. [The tag check](results/tags.csv) compares
against full-width fingerprints. The observed zero collisions for the selected
layout do not guarantee zero collisions for new text.

### Validation and controls

The smaller pilot workers are compiled in ignored copies under
`target/climb/cache`. The original reference layout comes from 28e6a8f.
Keep the scorer and selected packs fixed once a draw is scored.

```sh
python3 "$c/footprint.py"
python3 "$c/nibble.py" ranked 0 1 5 7 8 9 10 11 12 13 14 15 16 18 19 20 21 22 25
python3 "$c/probe.py" build ranked 4:p16+d20
python3 "$c/thermal.py" build
python3 "$c/thermal.py" assess
python3 "$c/taglab.py" report
python3 "$c/spread.py" build
python3 "$c/compare.py"
python3 "$c/evaluate.py" development
python3 "$c/evaluate.py" fresh
python3 "$c/tails.py"
```

The first validation command for the comparison checks the exact reference,
older Segmented outputs and alternative count implementations. Fresh scoring
uses independent tokenizers on every input and stops on a mismatch. The
Kimi route uses the lab's existing piece boundary adapter. This is not an
independent check of that boundary convention. No validation or test counts
are used in fitting. Reproducing a comparison with a different binary
requires a separate results directory or a clean experiment worktree.
The manifest checks intentionally fail on mixed runs.

### Development screens

These are exploratory. They reuse earlier evaluation panels. Keep them
separate from the three frozen comparisons. These calls go after the initial
validation block. The `probe.py`, `wide.py` and `latin.py` build steps
reuse one private executable, so run each assessment before the next build.

```sh
python3 "$c/tiny_fit.py" wide p16+d21 p16+d19 p16+z21 p16+d22 \
  --ids 0 8 11 --steps 26 --agreement 0.08
python3 "$c/wide.py" build
python3 "$c/wide.py" assess
python3 "$c/tiny_fit.py" latin $(python3 -c 'import latin; print(*latin.SPECS)') \
  --ids 0 8 --steps 21 --penalty .5 --agreement 0 --short-ascii
python3 "$c/latin.py" build latin
python3 "$c/latin.py" screen latin --ids 0 8
python3 "$c/trim.py" build
python3 "$c/trim.py" assess
python3 "$c/tiny_fit.py" l1 p16+d16 p16+z16 p16+h16 p16+r16 p16+d15 p16+d17 p16+z18 \
  --ids 0 8 --steps 26 --agreement 0.08
python3 "$c/engine.py" build
python3 "$c/engine.py" assess
python3 "$c/quartet_fit.py" small a16 b16 c16 d16 a18 b18 c18 d18 c20 d20 \
  --steps 20 --stride 2 --ids 0 8
python3 "$c/quartet.py" build
python3 "$c/quartet.py" assess
python3 "$c/launch.py" build
```

The [loop study](results/engine.csv) includes implementations required
to preserve every count. Its tests include synthetic lengths, UTF-8 and
repeated inputs. [Weights and errors](results/size.csv) distinguish
a stand-alone scorer, a second scorer for longer texts, a short-word table
and a smaller direct-mapped table. The [four-byte screen](results/quartet.csv)
tests only the longer path. Check [length groups](results/lengths.csv)
before interpreting pooled results.

### Follow-up coefficients and counts

These use the fixed sixth draw and the [decision criteria](FOLLOWUP.md).
The three groups match the primary fit. The pair scorer fits the same
training rows. The four-byte model uses strings longer than 128 bytes
and optimizes the interior of both four-byte alignments, keeping the
original Compact edges where needed.

```sh
fit_group() {
  python3 "$c/quartet_fit.py" final b16 --ids "$@" --steps 26 &&
  python3 "$c/tiny_fit.py" long p16+h16 --ids "$@" --steps 26 --agreement 0.08
}
fit_group 0 5 8 11 13 16 25
fit_group 1 7 9 10 12 14
fit_group 15 18 19 20 21 22
python3 "$c/followup.py" assemble
python3 "$c/followup.py" check
python3 "$c/followup.py" build
python3 "$c/followup_run.py" check
python3 "$c/followup_run.py" score
```

The comparison includes the original implementation and the shared-load
kernel in the same binary. Both must match the previously frozen Compact
outputs on all 427,310 earlier cases plus each new input. [Independent
Python arithmetic](recount.py) reconstructs the sampling positions,
padding, scaling and rounding on ordinary long strings in the new set.

### A single small scorer per profile

The [development screen](results/plain_development.csv) uses the earlier
panels with at least 20 ordinary texts over 512 bytes. It reports the
three size bands separately. No seventh draw text participates. Each
pilot uses one training row in three and four profiles. The five full fits
use all eligible rows. The 128 KiB variant reuses the pair fit from the
preceding section. Keep the order of the profile batches fixed.

```sh
fit_pilot_plain() {
  python3 "$c/tiny_fit.py" "$@" --ids 0 5 8 11 --steps 16 --stride 3 --agreement 0.08
}
fit_pilot_plain plain p16 p16+c16 p16+h12 p16+h14 p16+h15 p16+h16 p16+d14 p16+r14 \
  l15+h13 l15+h15 u14+h12 u14+h14 u14+h16
fit_pilot_plain smaller u14+r14 l15+r14 u14+d14 u14+r15 p16+r15 p16+r14+h14 \
  u14+r14+h14 u14+r13+h13 u14+r12+h14 u14+h15
python3 "$c/stand_screen.py" plain
python3 "$c/stand_screen.py" smaller
fit_plain_group() {
  python3 "$c/tiny_fit.py" plainfull u14+r14 u14+r14+h14 p16+r14 p16+r14+h14 \
    --ids "$@" --steps 26 --agreement 0.08
}
fit_plain_group 0 5 8 11 13 16 25
fit_plain_group 1 7 9 10 12 14
fit_plain_group 15 18 19 20 21 22
for stage in plainfull long; do
  python3 "$c/stand_screen.py" "$stage" --ids 0 1 5 7 8 9 10 11 12 13 14 15 16 18 19 20 21 22 25
done
python3 "$c/stand_screen.py" summary
python3 "$c/stand.py" assemble
python3 "$c/stand.py" check
python3 "$c/stand.py" build
python3 "$c/stand_run.py" check
python3 "$c/stand_start.py" build
python3 "$c/screening.py" build
python3 "$c/ordered.py" build
python3 "$c/link.py"
python3 "$c/stand_run.py" score
python3 "$c/lines.py"
python3 "$c/profile_bound.py"
python3 "$c/pair_check.py" build
python3 "$c/pair_check.py" check
```

The [prototype](plain.rs) supports all five layouts. Each pack has an
eight-byte header, with the letter P, three bit widths (zero means absent),
the family ID and three zeros. The base bytes are unsigned with a bias of 64.
Adjustments are signed bytes. See [pack hashes](plain_packs.json).
The small local command below accepts all five layouts. It includes the
[run-rate optimization](rate_slice.rs) tested in the private executable
size study. The timing worker uses the same general run helpers as Compact.
The executable sizes and the sizes of the scoring tables are separate.

```sh
cd target/climb/cache
shasum -a 256 plain/o200k-plain48.tlp
printf '%s' 'Count these words once.' | plain-cli/target/release/plain plain/o200k-plain48.tlp
cd ../../..
```

The 128 KiB layout also works with the Rust core's optional
[`Pair128`](../../src/v3/pair128.rs) estimator. The parity check runs
the current source in a separate Rust worker, checks the metadata, and
compares counts with the prototype. The [example](../../examples/pair128.rs)
reads the pack once and accepts any number of UTF-8 files. Omit the files
to read stdin as one string. Check the digest before using any pack.

```sh
pack=target/climb/cache/plain/o200k-plain128.tlp
shasum -a 256 "$pack"
cargo run --offline --locked --release --features experimental --example pair128 -- "$pack" README.md docs/first-pass.md
```

### Calibrating the small table and varying the sampling budget

The [eighth draw](BALANCE.md) varies two things separately. The
[calibration fit](center_fit.py) uses the original training data and
changes only the adjacent-byte coefficients. The smaller sampling
experiment uses the original table and halves the cap in a private
copy of the Rust traversal. Neither changes the Rust example's behavior.

Run these after fitting, building and scoring through draw seven. The
development screens use earlier data through draw six. Only the eight
calibration splits supply target values to the fitting procedure.
The external comparison texts and weights remain local.

```sh
python3 "$c/center.py" aggregate
python3 "$c/center.py" pilot
python3 "$c/center_screen.py"
python3 "$c/budgets.py"
python3 "$c/center.py" assemble
python3 "$c/center.py" check
python3 "$c/balance.py" score
python3 "$c/uncertainty.py"
python3 "$c/cross.py" build
python3 "$c/cross.py" report
```

The last three commands are post-run diagnostics. The bootstrap keeps
the profiles of one text together when reconstructing the aggregate
criteria. The [interaction replay](cross.py) checks all four combinations
against independent arithmetic and the existing results on draws seven
and eight. It involves no fitting, new timing or changes to the decisions
on the individual variants.

Verify the [original](plain_packs.json) and [adjusted](center_packs.json)
pack digests before use. The alternative pack for o200k is
`target/climb/cache/center/packs/o200k.tlp`. Both layouts work with the
same Rust Pair128 example. The 2 KiB sampling change lives in the private
worker only.

### Equivalent loads and sampler comparisons

First build the [load experiment](reads.py) and check against the
integrated scorer on the seventh and eighth draws and synthetic cases.
For the [size comparison](scale.py), retain the earlier lab's
`target/climb/sizes` and `target/climb/by_size` directories produced
with `python3 lab/climb/labels.py sizes`. The [digests](scale_inputs.json)
pin the actual UTF-8 inputs. The full samplers get access to an
initialized pool of four threads in this diagnostic.

```sh
python3 "$c/reads.py" build
python3 "$c/reads.py" check
python3 "$c/scale.py" build
python3 "$c/scale.py" score
python3 "$c/gather.py" build
python3 "$c/gather.py" check
```

### Timing with a quiet host

Use a new log name for each campaign. In a second terminal at this worktree,
start the observer before timing. Replace `cache-run` in **both** terminals
if that name is in use. Use the Python environment with psutil and permission
to observe processes. The observer stores only aggregate counts and CPU load.

```sh
export MONITOR=cache-run
python3 lab/climb/quiet.py watch "target/climb/$MONITOR.jsonl" 43200
```

In the original terminal, finish builds and fitting first. Run one timing
program at a time. The guard requires 30 seconds free of observed builders
and competing Tocolo jobs, three seconds of at most 15% host load, and
at most 18% background load throughout. A gap over 0.60 s invalidates
a trial. If the host stays busy, let other work finish. Repeating a command
resumes from verified complete rotations. The programs fail closed if a
hash or the observer data no longer match.

If the observer expires, allow the timing command to stop. Restart the
observer with a new log name. Use the new name for `MONITOR` in the
original terminal and put previous log names, oldest first and separated
by commas, in `MONITOR_HISTORY`. Resume the interrupted command on the
same boot. Logs may not overlap. The guard checks the new lead-in and
the final audit reads the previous observations as well.

The first two searches below are needed only for the historical development
portion of the observer audit. They compile in the private probe directory
and use earlier training fits. These examples use Bash or zsh.

```sh
export MONITOR=cache-run
python3 "$c/replay.py"
python3 "$c/tiny_fit.py" screen $(python3 -c 'import probe; print(*probe.SPECS)') \
  --stride 3 --steps 16
python3 "$c/probe.py" build screen
python3 "$c/race.py" screen
base=(p16+d18 p16+d20 p16+z20 p16+c16+z20 p16+c16+r18+d20)
python3 "$c/tiny_fit.py" deeper "${base[@]}" --steps 22
python3 "$c/book_fit.py" --bits 18 19 20 --ways 2 --ids 0
specs=("${base[@]}")
for width in 2 4; do
  for key in "${base[@]}"; do specs+=("$width:$key"); done
done
python3 "$c/probe.py" build deeper "${specs[@]}"
python3 "$c/race.py" deeper "${specs[@]}" --bits 18 19 20 --trials 7
python3 "$c/thermal.py" measure --ids 0 5 8 11 \
  --groups short_commands short_clinc short_prompts short_mixed contexts --trials 5 --tag dev
python3 "$c/spread.py" measure
python3 "$c/trim.py" measure
python3 "$c/engine.py" measure
python3 "$c/quartet.py" measure
python3 "$c/first_pass.py" development
python3 "$c/first_pass.py" fresh
python3 "$c/bursts.py" measure
python3 "$c/launch.py" measure
python3 "$c/followup_run.py" first
python3 "$c/followup_run.py" isolated
python3 "$c/stand_run.py" first
python3 "$c/stand_run.py" isolated
python3 "$c/stand_start.py" measure
python3 "$c/screening.py" measure
python3 "$c/ordered.py" measure
python3 "$c/balance.py" first
python3 "$c/reads.py" measure
python3 "$c/scale.py" first
python3 "$c/gather.py" first
```

To recreate the summaries on the development machine, keep the binary
and the raw trial directories for that campaign. The host observer audit
rereads its log, including the lead-in to each measurement. A partial
audit with `--partial` prints the available stages without replacing
the final report. Standard-library `audit.py` only needs the committed
aggregate files.

```sh
python3 "$c/development.py"
python3 "$c/report.py"
python3 "$c/bursts.py" report
python3 "$c/launch.py" report
python3 "$c/followup_run.py" report
python3 "$c/stand_run.py" report
python3 "$c/stand_start.py" report
python3 "$c/screening.py" report
python3 "$c/ordered.py" report
python3 "$c/balance.py" report
python3 "$c/reads.py" report
python3 "$c/scale.py" report
python3 "$c/gather.py" report
python3 "$c/guard_report.py"
python3 -I "$c/audit.py"
touch "target/climb/$MONITOR.stop"
```
