# Calibration and evaluation

Light builds and runs offline using the tables in `src/`. The lab is for
developers who want to reproduce the [numbers](../docs/accuracy.md) or add a
family. It is outside the counting path. The lab never opens a sibling
checkout and treats evaluation source code as text.

## Reference

Use a full Git clone that contains `aeb5862095ad4af98f802563f786329bfdb76568`.
The first run of `reference.py` exports that commit into `target/reference/`
with `git archive`. Only that isolated export receives the local Rust helper
and the original Tocolo build. A source ZIP without Git history is sufficient
to build Light but cannot reconstruct the reference by itself.

Prepare the Rust dependencies for that commit in the local Cargo cache
before an offline build. From the Light root, a minimal reference check is

```sh
export CARGO_NET_OFFLINE=true
python3 lab/reference.py --bundled
```

For all profiles, stage the SHA-256-named files described by the reference's
`data/artifacts.json` in a separate read-only directory. The lab copies
only required files into `target/assets/` and checks SHA-256 on every run.
Use sources you are authorized to access. Model licenses and access conditions
vary. Do not ship these caches. `--assets` is optional with a complete cache.

```sh
python3 lab/reference.py --assets "$ASSETS"
```

The [oracle](oracle.rs) checks the requested reference quality and artifact
identity for each model. The 19 exact local representatives and seven
reconstructions or proxies are reported separately. The reference for a
provider family may differ from the provider's current service.

## Inputs

The recorded run used CPython 3.13.1 to generate texts, CPython 3.12.12 with
NumPy 2.5.5 for fitting and reports, and Rust 1.100.1 for counts. Use `python3`
for text generation. Set `PY_NUMPY` to the Python executable with NumPy.
Sorted inputs, fixed seeds, archive hashes and the complete generated text
digests guard against drift. A different BLAS, locale catalog, source tree
or Python version can change results. Review any change before accepting it.

| Split | Texts | Role |
| --- | ---: | --- |
| Fit | 33,030 | Learn feature groups, rates, sparse corrections and tiny densities |
| Development | 4,626 | Choose parameters and verify neighboring model routes |
| Validation | 1,016 | Diagnose errors during development |
| Independent | 6,082 | Compare text estimates after fitting |
| Long technical | 268 | Compare sampling on code, Markdown and mixed documents |
| English | 29,748 | Evaluate distinct real English prompts and responses after freezing the scorer |
| TokenX | 9 + 3 | Reproduce the tagged benchmark and its own holdout |

Fit and development are disjoint strings drawn from related sources.
Validation has seven trivial overlaps with development. The three independent
sets exclude exact duplicates in earlier splits and in each other. Translation
pairs and mixed sections are correlated. The lab does not use any external,
long, English, validation or TokenX labels for fitting. Once a result informs tuning,
use fresh evaluation data for the next independent claim.

Stage these inputs without unpacking archives. Their expected digests are in
[corpus.py](corpus.py), [holdout.py](holdout.py) and [tokenx.py](tokenx.py).
The full text, group and count digests are in [datasets.json](../docs/datasets.json).
The archives and derived text files remain local. See each upstream source
for its own terms.

| Location relative to the root | Source |
| --- | --- |
| `target/esaxx-rs-0.1.10.crate` | [Cargo archive](https://crates.io/crates/esaxx-rs/0.1.10) with *Around the World in Eighty Days* |
| `target/udhr2.zip` | [NLTK translations](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/udhr2.zip) |
| `LIGHT_GLIB` | GLib 2.90.1 `share/locale` with `glib20.mo` translations |
| `LIGHT_GO` | Go 1.27.4 source distribution root |
| `target/typescript-5.9.3.tgz` | [TypeScript package](https://registry.npmjs.org/typescript/-/typescript-5.9.3.tgz) |
| `target/xtext-0.40.0.zip` | [Go x/text](https://proxy.golang.org/golang.org/x/text/@v/v0.40.0.zip) |
| `target/Isaac.Newton-Opticks.txt` | `src/testdata/Isaac.Newton-Opticks.txt` from that Go distribution |
| `target/bench/xquad.tar.gz` | [XQuAD source archive](https://codeload.github.com/google-deepmind/xquad/tar.gz/refs/heads/master) |
| `target/bench/mt_bench.jsonl` | [MT-Bench questions](https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl) |
| `target/bench/HumanEval.jsonl.gz` | [HumanEval](https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz) |
| `target/bench/databricks-dolly-15k.jsonl` | [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) by Databricks, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `target/bench/*.crate` | Cargo archives for `regex-1.13.2`, `tokio-1.54.1`, `memchr-2.8.4` and `serde_json-1.0.157` |
| `target/tools/tokenx-2.2.1.tgz` | [TokenX npm package](https://registry.npmjs.org/tokenx/-/tokenx-2.2.1.tgz) |
| `target/tools/tokenx-source-2.2.1.tgz` | [TokenX source tag](https://codeload.github.com/johannschopplich/tokenx/tar.gz/refs/tags/v2.2.1) |

Some upstream branch URLs can change. A local copy with the specified hash
is authoritative for a reproduction. Further development data comes from
the pinned Tocolo export, [original English passages](prose.txt), [short
multilingual examples](languages.txt) and synthetic strings. The validation
split includes Tocolo fixtures and [short prompts](short.txt).

## Rebuild

Run the following in a clean Light checkout with the full reference and data
available. The fitting steps **rewrite tracked parameters**. Compare the
results with the starting revision after the entire sequence completes.

```sh
export CARGO_NET_OFFLINE=true
export LIGHT_GO="$(go env GOROOT)"
export LIGHT_GLIB=/path/to/glib/share/locale
export PY_NUMPY=/path/to/python-with-numpy
python3 lab/corpus.py
python3 lab/corpus.py test
python3 lab/holdout.py external
python3 lab/holdout.py long
python3 lab/holdout.py english
"$PY_NUMPY" lab/catalog.py --verify --assets "$ASSETS"
"$PY_NUMPY" lab/tiers.py
"$PY_NUMPY" lab/pairs.py
"$PY_NUMPY" lab/fit.py
"$PY_NUMPY" lab/tiny.py
cargo fmt --all
python3 lab/examples.py --check
python3 lab/regression.py --check
"$PY_NUMPY" lab/report.py --check
cargo test --workspace --locked --offline
git diff --exit-code -- src docs examples tests
```

The English evaluation treats an instruction and optional context as a
single request, separated by a blank line. It processes requests before
responses and removes exact duplicates. No Dolly content ships in a package.

The first 25 profiles form a fixed panel for the shared v1 grouping and
robust row weights. The 18 exact members of that panel determine the Unicode
tier boundaries. New profiles share the feature definitions and receive their
own rates without shifting earlier families. See [method.md](../docs/method.md).
Each neighbor tested by `catalog.py --verify` must stay within 0.1% aggregate
absolute count difference on development and constant-byte probes. This is a
routing check, distinct from the error of the Light estimator.

To add a profile, append to [profiles.py](profiles.py), record its reference
quality, review the finite route list in [catalog.py](catalog.py) and add a
routing test. Rerun the full pipeline. Review the resulting report without
`--check` before refreshing [reference examples](examples.py), [reference
counts](regression.py) and the binding contract via `python3 scripts/fixtures.py`.
Preserve numerical IDs. Confirm earlier profile results, inspect tails and
measure the installed bindings. A new scorer can change outputs even if the
public API stays stable.

## Compare the installed code

```sh
python3 scripts/package.py --only js
python3 lab/tokenx.py --sets test external long english
"$PY_NUMPY" lab/compare.py --check
python3 lab/crosscheck.py
```

The last command uses `tiktoken` 0.14.0 and its locally populated
`TIKTOKEN_CACHE_DIR` for `o200k_base` and `cl100k_base`. The recorded run
matched 74,240 reference counts. The JavaScript comparison reads the packed
modules and verifies all four Light modes against Rust on 37,114 texts.

For new [timings](../docs/benchmarks.md), run the benchmarks serially on a
quiet machine. The Python harness needs the same `tiktoken` environment
as the cross-check above and both local wheels. It verifies all 26 profiles
and all four modes against the saved Rust predictions, then benchmarks the
English texts. These commands update tracked timing reports. Results vary
between machines and runs.

```sh
python3 scripts/package.py --only python --abi3
python3 lab/speed.py
python3 lab/python_speed.py
python3 lab/tokenx.py --bench --sets test external long english
python3 lab/timings.py
```

## Paired cost comparison

The [paired benchmark](../docs/tocolo.md) uses the English, external, long
and TokenX sets above. Complete the reference export, model cache, corpus
generation and installed JavaScript comparisons first. The archived
`target/lab/tokenx/predictions.json` must include `external long english`.
Keep the pinned TokenX npm archive in `target/tools/`. Use CPython with
tiktoken 0.14.0, its populated local cache and the Rust and Node build
dependencies already cached. The reference's Node lockfile pins Koffi.

Run the following from the Light root on a quiet host. Only the lab copy
under `target/reference` is used for regular Tocolo. The commands below
build local packages and replace the tracked aggregate report. The model
comparison intentionally exercises Qwen with and without its asset.

```sh
set -eu
export CARGO_NET_OFFLINE=true
python3 scripts/package.py --only js
python3 scripts/package.py --only python --abi3
python3 target/reference/scripts/package_native.py --only wheel
npm_config_offline=true npm_config_cache="$PWD/target/npm-cache" \
  python3 target/reference/scripts/package_native.py --only node
for run in 1 2 3; do
  python3 lab/tocolo_cost.py
  python3 lab/tocolo_platforms.py
  cp target/lab/cost/results.json "target/lab/cost/pass-$run.json"
done
python3 lab/tocolo_platforms.py --startup
python3 lab/tocolo_report.py
```

The [Python benchmark](tocolo_cost.py) checks the reference labels and
default sampling threshold. The [platform runner](tocolo_platforms.py)
compiles the [single-threaded Rust benchmark](tocolo_cost.rs) in an isolated
workspace, stages the three npm packages, runs the [Node benchmark](tocolo_cost.mjs)
and checks all shared outputs against the wheels. It writes raw checks and
timings to `target/lab/cost/`. To repeat validation of the last process
without retiming use `python3 lab/tocolo_platforms.py --verify-only`.
To check the committed report from its snapshot alone, run
`python3 lab/tocolo_report.py --check`. This last check needs only Python.

## Other estimators

The [peer comparison](../docs/peers.md) builds on the paired test above.
Complete that setup and stage the following public inputs in
`target/tools/peers/`. Use the exact filenames. [peers.py](peers.py) checks
SHA-256 and the pinned ZLogic source tree before importing the local modules.

| File | Source |
| --- | --- |
| `tokenestimate-v0.1.0.zip` | [Go module archive](https://proxy.golang.org/github.com/infinigence/tokenestimate/@v/v0.1.0.zip) |
| `tocount-v0.5.tar.gz` | [ToCount v0.5](https://codeload.github.com/openscilab/tocount/tar.gz/refs/tags/v0.5) |
| `token-calibrator-1.0.1.tar.gz` | [ZLogic Git archive](https://codeload.github.com/zlogic-labs/token-calibrator/tar.gz/ef0e5485c27ec050e6b6f0111d44ddd74df1bed7) |
| `kimi-k2.tiktoken` | [Kimi K2 merge ranks](https://huggingface.co/moonshotai/Kimi-K2-Instruct/resolve/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/tiktoken.model) |
| `tokenization_kimi.py` | [Kimi K2 tokenizer definition](https://huggingface.co/moonshotai/Kimi-K2-Instruct/resolve/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/tokenization_kimi.py) |

The Python wheel for ToCount 0.5 failed to import `tocount.rule_based`
on this host. Use the tagged source for the whole package. The ZLogic
archive supplies Python, Go, Rust and TypeScript implementations. Verify
that the local cache also has `once_cell` 1.21.4 and keep the TypeScript
archive listed above in `target/`. Use Go 1.23.11 or later with cgo, a C
compiler, and a Rust toolchain compatible with the reference. The recorded
build ran on macOS arm64. The Go loader path also supports Linux.

```sh
set -eu
export CARGO_NET_OFFLINE=true
python3 lab/peers.py prepare
for run in 1 2 3; do
  python3 lab/peers.py python
  cp target/lab/peers/python.json "target/lab/peers/python-$run.json"
done
python3 lab/peers.py compiled
python3 lab/peers.py diagnostics
python3 lab/peers_report.py
python3 lab/peers_report.py --check
```

Preparation extracts the literal splitting pattern from the Kimi definition
without executing it. It verifies ordinary-text counts and separates the
33,030 fitting rows from all evaluation texts. The ZLogic trainer sees
exact labels for those fitting rows. The domain comparison uses predefined
groups inside that split. The portable matrices, predictions and corpora
stay in `target/lab/peers/`. The [compiled runner](peers_compiled.py) checks
the actual Go, Rust and JS results on every string. Diagnostics compare
three TokenX articles and their paragraphs using the Kimi tokenizer.
The last check reads only tracked files and needs no external Python packages.
