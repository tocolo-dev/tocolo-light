# Calibration and evaluation

Light builds and runs offline using the tables in `src/`. The lab is for
developers who want to reproduce the [numbers](../docs/accuracy.md) or add a
family. It is outside the counting path. The lab never opens a sibling
checkout and treats evaluation source code as text.

The Rust crate and native kits include this guide for attribution. Links to
scripts and archived reports point to the matching release source on GitHub.
Use a full source checkout to run the lab.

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

The [oracle](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/oracle.rs) checks the requested reference quality and artifact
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
[corpus.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/corpus.py), [holdout.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/holdout.py) and [tokenx.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/tokenx.py).
The full text, group and count digests are in [datasets.json](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/datasets.json).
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
the pinned Tocolo export, [original English passages](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/prose.txt), [short
multilingual examples](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/languages.txt) and synthetic strings. The validation
split includes Tocolo fixtures and [short prompts](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/short.txt).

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
own rates without shifting earlier families. See [method.md](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/method.md).
Each neighbor tested by `catalog.py --verify` must stay within 0.1% aggregate
absolute count difference on development and constant-byte probes. This is a
routing check, distinct from the error of the Light estimator.

To add a profile, append to [profiles.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/profiles.py), record its reference
quality, review the finite route list in [catalog.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/catalog.py) and add a
routing test. Rerun the full pipeline. Review the resulting report without
`--check` before refreshing [reference examples](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/examples.py), [reference
counts](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/regression.py) and the binding contract via `python3 scripts/fixtures.py`.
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

The [paired benchmark](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/tocolo.md) uses the English, external, long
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

The [Python benchmark](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/tocolo_cost.py) checks the reference labels and
default sampling threshold. The [platform runner](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/tocolo_platforms.py)
compiles the [single-threaded Rust benchmark](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/tocolo_cost.rs) in an isolated
workspace, stages the three npm packages, runs the [Node benchmark](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/tocolo_cost.mjs)
and checks all shared outputs against the wheels. It writes raw checks and
timings to `target/lab/cost/`. To repeat validation of the last process
without retiming use `python3 lab/tocolo_platforms.py --verify-only`.
To check the committed report from its snapshot alone, run
`python3 lab/tocolo_report.py --check`. This last check needs only Python.

## Other estimators

The [peer comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/peers.md) builds on the paired test above.
Complete that setup and stage the following public inputs in
`target/tools/peers/`. Use the exact filenames. [peers.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/peers.py) checks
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
stay in `target/lab/peers/`. The [compiled runner](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/peers_compiled.py) checks
the actual Go, Rust and JS results on every string. Diagnostics compare
three TokenX articles and their paragraphs using the Kimi tokenizer.
The last check reads only tracked files and needs no external Python packages.

## Rust v2 experiments

The [v2 results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/v2.md) use the same pinned local reference, ABI
family order and ASCII run probes as v1. Only two dedicated calibration
splits supply the fitting labels. The old external, long, English, test and
TokenX sets are **development or validation** for v2. The first v2 evaluation
and its format tests are also validation after the pair-rate refinement.
The raw strings help exclude overlap. The five confirmation sets were
scored after freezing the revised rates, steps, windows and sampling budgets.
Treat these sets as validation if their scores guide subsequent changes.

### Staged data and credits

Start with the v1 corpus, token counts, isolated reference, local assets
and TokenX comparison above. The two `tokenx-*.json` input arrays under
`target/lab/cost` and `target/lab/tokenx/tokenx.mjs` must be present.
All raw data, cached tokenizer files and predictions remain under `target/`.
Review upstream terms and attribution before any external distribution.

The following files belong in `target/experiments/sources`.
[v2_data.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_data.py) and [v2_holdout.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_holdout.py) specify SHA-256
digests. Some sources change over time. Preserve the pinned snapshots when
reproducing the run.

| File | Source and use |
| --- | --- |
| `wordfreq.whl` | Robyn Speer, [wordfreq 3.1.1](https://pypi.org/project/wordfreq/3.1.1/), Python wheel. [Project citation](https://doi.org/10.5281/zenodo.7199437). Sampled frequency lists and generated phrases. The data notice cites CC BY-SA 4.0 and upstream acknowledgements including Google Books Ngrams. |
| `<code>.tsv.bz2` | Sentences by [Tatoeba contributors](https://tatoeba.org/en/downloads) from the [per-language exports](https://downloads.tatoeba.org/exports/per_language/) using `<code>/<code>_sentences.tsv.bz2`. The download page lists CC BY 2.0 FR and a CC0 subset. Codes are ara, cmn, deu, ell, eng, fra, hin, jpn, kor, ron, rus, spa, tha, tur and vie. |
| `wiki2.parquet` | [WikiText-2 raw v1 training partition](https://huggingface.co/datasets/Salesforce/wikitext/tree/main/wikitext-2-raw-v1), Wikipedia contributors and Merity, Xiong, Bradbury and Socher. See the [dataset card](https://huggingface.co/datasets/Salesforce/wikitext) for attribution and share-alike terms. |
| `pg23950.txt` | Luo Guanzhong, [Three Kingdoms](https://www.gutenberg.org/ebooks/23950), Project Gutenberg UTF-8 text. |
| `alpaca_data.json` | Evaluation only, [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca). Its research dataset carries a CC BY-NC 4.0 notice. No prompts or responses were used for training or included in the release files. |
| `MLQA_V1.zip` | Evaluation only, [MLQA](https://github.com/facebookresearch/MLQA), Lewis et al. and Wikipedia contributors, [v1 archive](https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip). The dataset notice lists CC BY-SA 3.0. |

Stage the following under `target/experiments/code`. Keep npm and Cargo
archives intact. For each Python directory place the contents of the
named package inside its versioned folder, with `__init__.py` directly
in that folder. [v2_sources.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_sources.py) hashes sorted relative
paths and content for every `.py` file. The code is read only as data.

| Stage | Files |
| --- | --- |
| Fit | [types-node-22.20.1.tgz](https://registry.npmjs.org/@types/node/-/node-22.20.1.tgz), [babel-parser-7.29.0.tgz](https://registry.npmjs.org/@babel/parser/-/parser-7.29.0.tgz), [pydantic-2.12.5](https://pypi.org/project/pydantic/2.12.5/) and [requests-2.32.5](https://pypi.org/project/requests/2.32.5/) |
| Initial evaluation | [zod-4.4.3.tgz](https://registry.npmjs.org/zod/-/zod-4.4.3.tgz), [click-8.3.1](https://pypi.org/project/click/8.3.1/), [chrono-0.4.45.crate](https://crates.io/crates/chrono/0.4.45), [clap_builder-4.6.7.crate](https://crates.io/crates/clap_builder/4.6.7), [hashbrown-0.17.2.crate](https://crates.io/crates/hashbrown/0.17.2), [rayon-1.12.0.crate](https://crates.io/crates/rayon/1.12.0) |
| Confirmation | [urllib3-2.8.0](https://pypi.org/project/urllib3/2.8.0/), [charset-normalizer-3.5.3](https://pypi.org/project/charset-normalizer/3.5.3/), [syn-2.0.119.crate](https://crates.io/crates/syn/2.0.119), [serde-1.0.230.crate](https://crates.io/crates/serde/1.0.230), [regex-syntax-0.8.12.crate](https://crates.io/crates/regex-syntax/0.8.12) |

Stage three additional evaluation files in `target/experiments/confirmation`.
[v2_confirm.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_confirm.py) verifies all digests before use.

| File | Source |
| --- | --- |
| `bfcl-simple.json` | [Berkeley Function Calling Leaderboard](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/README.md), [v4 simple Python data](https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json) |
| `bfcl-answers.json` | [Berkeley v4 allowed arguments](https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_simple_python.json) |
| `vega-datasets-2.9.0.tgz` | [Vega Datasets 2.9.0](https://registry.npmjs.org/vega-datasets/-/vega-datasets-2.9.0.tgz), see [per-dataset sources](https://github.com/vega/vega-datasets/blob/main/datapackage.json) |

### Calibration and checks

`PY_V2` is CPython 3.12.12 with NumPy 2.5.5, SciPy 1.18.0, msgpack 1.1.2
and PyArrow 26.0.1. `python3` for the independent checks is CPython 3.13.1
with tiktoken 0.14.0 and its cached encodings. The local source tree is
sufficient to run the Rust counter and its tests without any of these inputs.

`v2_data.py` retains 485,108 rows after removing 70,150 blanks or duplicates
and 200 overlapping passages. A protected passage contributes lowercase,
whitespace-normalized 96-character spans at stride 24. Each candidate is
checked at every position. This catches every shared normalized span of at
least 119 characters. Shorter matches can remain. The scalar-run fit
separately probes 66,432 repeated inputs of length 48 scalars.

[v2_fit.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_fit.py) builds sparse count matrices with a class prior,
65,536 raw byte pairs and 131,072 four-byte hash buckets. It solves a
regularized, weighted least squares problem for each step size using
56 preconditioned conjugate-gradient iterations. All 26 profiles share the
design, with separate target counts. The class prior is folded into the pair
table before rounding. Pairs use little-endian signed 16-bit units of 1/4096
token. Corrections use signed 8-bit units of 1/32 token. Export fails on
overflow. The fit depends on the pinned data, row order and numerical stack.

The second stage holds the four-byte tables fixed. It uses the first-stage
corpus and 35,439 new probes from [v2_formats.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_formats.py) to fit
residuals from the quantized tables. These probes vary numeric widths,
separators, JSON formatting and string escaping. Only the 2,025 pairs
composed of ASCII digits, punctuation, CR, LF and tab may change. The
adjustment takes 36 iterations with a ridge penalty of 12. Both stages
are combined into the existing files, with no new runtime operations.

```sh
export CARGO_NET_OFFLINE=true
export PY_V2=/path/to/python-with-v2-lab-dependencies
"$PY_V2" lab/v2_data.py
"$PY_V2" lab/v2_runs.py --check
"$PY_V2" lab/v2_holdout.py
python3 lab/crosscheck.py v2/alpaca v2/mlqa v2/code
python3 lab/v2_sizes.py
"$PY_V2" lab/v2_formats.py
"$PY_V2" lab/v2_fit.py --check
"$PY_V2" lab/v2_confirm.py
python3 lab/crosscheck.py v2/instructions v2/languages v2/projects v2/functions v2/records
"$PY_V2" lab/v2_benchmark.py prepare parallel mixed structured serial node
"$PY_V2" lab/v2_report.py
```

The `--check` steps compare regenerated tables byte for byte. Omitting
`--check` writes candidate tables to `target/lab/v2` for separate review.
The final command writes [v2.json](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/v2.json). To verify a saved
local run with its original raw batches, use `lab/v2_report.py --check`.
Timings change on rerun. For the named evaluation and validation sets,
the report compares timed v1 Balanced and all four v2 predictions with
the separate evaluator. It also checks every timed regular count against
its labels and verifies sampled results where all calls used the fallback.
The size series uses independent tiktoken recounts of complete blocks,
including any changed boundary counts.

The mixed experiment runs the parallel reference on two arrangements of
the same source material. [v2_sizes.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_sizes.py) takes a seeded random
proportion of the three initial corpora, divides each section into eight pieces
and changes their order while preserving the number of separators. No piece
is reused within a given size and layout. The same sources are reused across
sizes. The report records the absolute change in signed relative error in
percentage points for each layout pair, summarized by median and maximum.

The structured experiment uses six seeded format tests with 256 inputs
each. They cover 1, 4, 12 and 32 records. JSON variants and nested calls
reuse English evaluation strings. Logs, decimal CSV and random Base64
are generated independently. All are raw text, including the JSON wrappers.
The regular counts must match tiktoken on each complete input.

[v2_holdout.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_holdout.py) starts with 15,000 random Alpaca pairs, 640
monolingual MLQA pairs per language and nonoverlapping source fragments
from six projects. It rejects normalized duplicates and applies the same
passage check to previous data, the v2 fit and prior evaluation examples.
After filtering, there are 29,442 English inputs, 8,948 MLQA inputs and
1,132 code inputs. Pairs need not survive together. These sets informed
the choice of refinement. Their labels never enter the optimization.

The final evaluation excludes both calibration splits, all previous
evaluation strings, the format stress tests, Unicode runs and earlier
confirmation inputs under the same duplicate and passage rules. It uses
15,000 other Alpaca pairs, 420 MLQA development pairs per language,
different Rust and Python packages, 400 Berkeley function examples, and
chunks of four JSON and five CSV files. The function inputs comprise
message/schema JSON and serialized calls using the first allowed value
per argument. CSV chunks preserve the original lines. JSON chunks are
serialized as compact or indented arrays. No function is executed.
The retained counts are 29,415, 5,863, 663, 668 and 2,024 respectively.

For the before/after comparison, build the initial scorer in isolation
and feed it the identical binary inputs. Each output has the same layout
as `v2-predictions.bin`. Use `lab/v2_report.py`'s `load` and `accuracy`
functions to compare the two, replacing the five estimator columns in
the prediction array and retaining both length baselines. Grouping by
the second column of `groups.json` separates calls and CSV rows.

```sh
old=target/lab/v2/initial
mkdir -p "$old"
git archive f8fe6f162cf04bbaf07d986229bf33c098a42f9d | tar -xf - -C "$old"
cargo build --manifest-path "$old/Cargo.toml" --offline --release --locked \
  -p tocolo-light-lab --bin light-eval-v2
for group in instructions languages projects functions records; do
  "$old/target/release/light-eval-v2" < "target/lab/v2/$group/texts.bin" > "$old/$group.bin"
done
```

For the [additional peer comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/v2-peers.json), complete the
previous peer setup including `target/lab/peers/matrices.json`, then run
`python3 lab/v2_peers.py --check`. The script also checks the Kimi
reference against the independent encoding on every fresh text.

### Optional CPU experiments

The [kernel comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/v2_kernels.rs) checks identical interior sums
before timing. Each result line lists the input, text count, bytes and four
median nanosecond times in order. These cover scalar, four-lane hashing,
a split from inside a running two-thread pool and a split submitted from
outside the pool. Only the experimental workspace needs these crates.
Repeat three times and take the median for each column.

```sh
mkdir -p target/lab/v2/kernels
cat > target/lab/v2/kernels/Cargo.toml <<'EOF'
[workspace]
[package]
name = "v2-kernels"
version = "0.0.0"
edition = "2024"
publish = false
[dependencies]
fearless_simd = "=1.3.0"
rayon = "=1.12.0"
serde_json = "1"
[profile.release]
lto = "thin"
[[bin]]
name = "v2-kernels"
path = "../../../../lab/v2_kernels.rs"
EOF
cd target/lab/v2/kernels
cargo run --release --offline -- \
  ../bench/instructions.json ../bench/languages.json ../bench/projects.json \
  ../sizes/t512.json ../sizes/t1024.json ../sizes/t8192.json ../sizes/t128000.json
```


### CPU energy and sample budgets

Run the v2 setup above first, including the paired GPT-4o runs, the mixed
sizes and the pinned TokenX checkout. The energy experiment needs macOS
on Apple silicon with a recent SDK, a working task energy counter, Node
and a C compiler. It requires no administrator privileges. Use the same
Rust toolchain and Python environment as the time benchmark. Keep the
system otherwise idle. The lab uses the local reference export only.

```sh
python3 lab/energy.py pilot
python3 lab/energy.py measure
python3 lab/energy_report.py
python3 lab/energy_report.py --check
```

The pilot uses short batches on two workloads. Its output stays separate
from the three-process measurements. `--check` verifies the aggregate
against the stored local runs. A new measurement will have different
times and energy estimates. Review [the methodology](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/energy.md)
before replacing any published numbers.

`energy.py` builds both configurations of Tocolo and an isolated copy of
Light with [private caps](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/energy_caps.rs) under `target/lab/energy`.
The helper must reproduce Tiny, Fast and Balanced at their usual caps on
every text. The report checks the public counts against the original
benchmark and checks regular Tocolo against the independent labels. Raw
responses, input files and batch counters stay under `target/`. `build`
alone runs the offline Rust builds without starting energy measurement.

### Token boundary experiments

The [alternative Rust scorers](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/boundaries.md) run only in an
ignored copy of the crate under `target/lab/boundary`. Run the v2 setup
first, including the calibration data, 26 reference routes, the validation
inputs, tiktoken cache and prepared Rust benchmark inputs. The accuracy
checks use the Python environments described under
[Calibration and checks](#calibration-and-checks). Timing and energy
measurement have the additional prerequisites in
[CPU energy and sample budgets](#cpu-energy-and-sample-budgets).

Place these five unmodified crates.io archives alongside the other code
sources in `target/experiments/code`. [boundary_holdout.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/boundary_holdout.py)
pins their hashes and the previous data scripts pin the other inputs.

| Crate | Version |
| --- | --- |
| smallvec | 1.16.6 |
| url | 2.5.8 |
| tracing | 0.1.44 |
| time | 0.3.55 |
| winnow | 1.0.5 |

The two calibration splits are read by [boundary_labels.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/boundary_labels.py).
It reassembles every token's bytes into the original text and checks both
exact counts and token length digests. The [fit](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/boundary_fit.py) accepts
only those two pinned splits. It uses an empirical prior and 56 iterations
of the v2 solver. Keep the generated tables, source archives and raw
predictions local.

```sh
export CARGO_NET_OFFLINE=true
"$PY_V2" -m unittest discover -s lab -p 'test_*.py'
python3 lab/boundary_labels.py
"$PY_V2" lab/boundary_fit.py
"$PY_V2" lab/boundary_fit.py --check
python3 lab/boundary_benchmark.py test
"$PY_V2" lab/boundary_holdout.py
python3 lab/boundary_benchmark.py prepare
```

Preparation verifies 70,986 counts with tiktoken. The four additional
sets use previously unselected Alpaca pairs and MLQA paragraphs, five
new Rust packages and ten different Vega data files. The v2 duplicate
and overlap exclusions include the earlier evaluations. These data
must remain outside calibration, including any later changes to the fit.

For other exact references, the isolated Rust worker gets token spans
from the local Tocolo export. Each supported text must be partitioned
exactly, and the number of starts must agree with the pinned counts.
Unsupported spans are left out of the prior. The total-count fit still
uses those calibration examples. The report compares against the saved
v2 and two-profile results. The command below the checks sends a single
UTF-8 input through the same Rust scoring path. It includes any trailing
newline and reports estimates only.

```sh
"$PY_V2" lab/boundary_profiles.py spans fit report
"$PY_V2" lab/boundary_profiles.py fit report --check
printf '%s' 'hello world' | "$PY_V2" lab/boundary_profiles.py count --family o200k
```

Complete the CPU energy study first. The sampling report cross-checks
shared input predictions with its local raw runs. The sampling comparison
uses seven processes per runtime on the two short mixtures and three on
each remaining workload. Run timed batches without other compute jobs.
`pilot` is optional and
writes its own short measurements. The full experiment runs grouped,
shuffled and alternating-family controls. The second experiment holds
the tables fixed and changes the sampling policy. It also measures
length rules, the 512-byte switch, regular and sampled Tocolo, and
TokenX in its own Node process.

```sh
python3 lab/boundary_benchmark.py pilot measure
python3 lab/boundary_report.py
python3 lab/boundary_report.py --check
python3 lab/boundary_sampling.py measure report
python3 lab/boundary_sampling.py report --check
```

Use `--check` with the original measurements to reproduce a report
exactly. New timings differ. The report checks include the SHA-256
digests of the input files and scorer tables, identical counts between
processes, correct reference counts, and invariance to input order and
switching between GPT-4o and GPT-4.

### One lookup per three bytes

Run the token boundary setup through `boundary_profiles.py spans fit`
first, then the earlier sampling comparison. The latest
[comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/stride.md) uses only previously unseen examples
for the main result. The earlier datasets remain validation inputs.

Stage six source packages under `target/experiments/code` using the same
archive and Python tree conventions as the v2 experiment. These are
HTTPX 0.28.1, Jinja2 3.1.6, Flask 3.1.3, AnyIO 4.15.1, itertools 0.15.0
and crossbeam-channel 0.5.17. [stride_inputs.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/stride_inputs.py)
pins their digests and separates previous selections from this one.
It also reads the MLQA and Alpaca archives and nine additional data
files from the pinned Vega archive.

```sh
"$PY_V2" lab/stride_fit.py
"$PY_V2" lab/stride_fit.py --check
"$PY_V2" lab/stride_inputs.py
python3 lab/stride_benchmark.py prepare test
"$PY_V2" -m unittest discover -s lab -p 'test_*.py'
printf '%s' 'hello world' | python3 lab/boundary_count.py --family o200k --reference
```

The `prepare` step validates all 52,288 OpenAI labels against tiktoken.
The comparison command works with standard Python and the staged tables.
Pass `--reference` for the local exact count and signed errors, or `--json`
for all the experimental columns including both three-byte budgets.
Keep the lab-only binaries separate from public packages.
The Rust worker uses a private copy of the library, loads its tables
before timing and never contacts a service.

```sh
python3 lab/stride_benchmark.py measure
python3 lab/stride_report.py
python3 lab/stride_report.py --check
python3 lab/family_order.py measure report
python3 lab/family_order.py report --check
```

The first report checks seven processes per runtime on the new GPT-4o
set and three on each other workload. Accuracy transfer covers all 19
locally exact profiles. It cross-checks the previous sampling results
on all overlapping methods and inputs. The order experiment runs five
fresh processes per request order. It keeps all profiles resident at once,
requiring about 1 GiB of table memory. The same 26,144 requests are sent
in alternating and grouped order. Every routed estimate must be identical
after undoing the permutation. Generated weights and raw runs stay local.

### Shared correction experiment

Complete the preceding family order run first. The second experiment
uses its two request orders and adds the shuffled texts with GPT-4o as
the only active profile. It compares one common 1 MiB correction table
to 19 identical copies and separately trained corrections at 64 KiB,
256 KiB and 1 MiB per family. Each scorer has its own family-specific
trigram table. The worker keeps about 1.6 GiB of weights resident while
comparing all the methods with all 19 families active.

```sh
"$PY_V2" lab/shared_fit.py
"$PY_V2" lab/shared_fit.py --check
python3 lab/shared_report.py measure report
python3 lab/shared_report.py report --check
```

The fit reads the previous calibration tables and the original
calibration data only. Run the timing step without other compute jobs.
The report compares the new Rust results on 100,270 validation inputs
per family with the earlier reports. It checks the timing worker's
predictions against one-family runs, down to each routed request.

### Cross-family panel

Stage the earlier boundary, stride and paired tables first, including the
19 boundary masks. Use the same pinned reference, tokenizer artifacts,
TokenX bundle, local tiktoken cache and calibration data. This study adds
the Hugging Face `tokenizers` 0.22.2 Python package alongside tiktoken
0.14.0 for an independent encoding pass. It uses Python 3.13 for timing
and the existing `$PY_V2` Python environment for data preparation and
fitting. Every new raw input and generated table remains under `target/`.

Place these inputs in `target/experiments/panels/`. File names and SHA-256
digests are pinned in [panel_inputs.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/panel_inputs.py).

- `tydi-validation.parquet` comes from the
  [TyDi QA secondary task](https://huggingface.co/datasets/google-research-datasets/tydiqa/tree/main/secondary_task).
  Extract questions and passages as separate texts in nine languages.
- `dialogsum.test.jsonl` comes from [DialogSum](https://github.com/cylnlp/DialogSum/tree/main/DialogSum_Data).
  Use the dialogue and its first summary separately.
- `gsm8k-test.jsonl` comes from [GSM8K](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data).
  Keep the question separate from the full worked solution.
- In `target/experiments/code/` place the crates.io archives for
  serde_json 1.0.157, tokio 1.54.1, regex 1.13.2 and
  unicode-segmentation 1.14.0. Read Rust source as text.

The input builder reuses the previous whole-text and long-fragment
exclusions. Every retained row receives a local reference for all 26
profiles. Only the 19 exact routes enter accuracy metrics. The second
encoder pass counts ordinary tokens without a chat template. Differences
from the pinned reference are tallied and the independent counts take
precedence. The seven remaining columns measure agreement only.

```sh
"$PY_V2" lab/panel_inputs.py
python3 lab/panel_references.py
"$PY_V2" lab/compact_fit.py
"$PY_V2" lab/context_fit.py
python3 lab/panel_benchmark.py test develop
python3 lab/panel_benchmark.py measure
python3 lab/panel_report.py
python3 lab/panel_report.py --check
```

Use `--check` on either fit to reproduce the frozen tables byte for byte.
Fitting sees only the earlier `fit` and `formats` directories. The paired
training outputs supply the shared correction. The seven proxy fits use
only sequence totals. `develop` scores the three earlier comparison sets.
Run `measure` on an otherwise idle Apple silicon Mac. `resume` continues
an interrupted run with unchanged code, tables and inputs. The report
checks identical predictions in each process, methodology fingerprints
and exact reference parity. See [results and limitations](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/panel.md).

### Media metadata

Run the [cross-family panel](#cross-family-panel) first. The pinned
reference supplies image and audio processor fixtures under
`tests/fixtures/contracts` and `docs/evidence`. The additional
[Pydantic AI recordings](https://github.com/pydantic/pydantic-ai/tree/14fe0e18a7ab181c586af65ede1f5e3d29626447/tests/models/cassettes/test_multimodal_tool_returns)
are 13 revision-pinned public fixtures. The optional download reads
only their static files. The extractor checks their combined manifest
before parsing with PyYAML's safe C loader. It uses local `ffprobe` and
`ffmpeg` to recover dimensions, the video stream duration, soundtrack
presence and decoded sample counts. Keep the cache under `target/`.

```sh
"$PY_V2" lab/media_recordings.py --download
python3 lab/media_benchmark.py prepare test
python3 lab/media_benchmark.py measure report
python3 lab/media_benchmark.py report --check
```

Omit `--download` when the recordings are already staged. The media
core builds independently with `no_std` for Wasm. The CLI and the
measurement harness use a separate, ignored Cargo workspace. See the
[scope, results and usage examples](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/media-lab.md).

### Thread pools

Run after the [cross-family panel](#cross-family-panel). Only the private
test executable uses Rayon 1.12. Its Light dependency remains free of a
threading runtime. `partitions.rs` belongs to a private copy of the
boundary code and accepts a caller-supplied reduction. Timings use the
same 19-family panel's o200k results to verify every batch sum.

```sh
python3 lab/pool_benchmark.py test
python3 lab/pool_benchmark.py measure report
python3 lab/pool_benchmark.py report --check
```

Keep the machine idle during `measure`. The `resume` action continues
interrupted measurements with unchanged inputs and programs. The
[thread study](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/pools.md) compares one request with batches and
distinguishes an outside caller from a participant in the worker pool.

### Language coverage

Start with the cross-family panel, the corrections and the long contexts.
Stage the following files under `target/experiments/panels/languages`.
`language_inputs.py` pins each SHA-256. The
[Tatoeba exports](https://downloads.tatoeba.org/exports/per_language/)
are rolling snapshots. For each three-letter identifier except `flores`,
save `<code>/<code>_sentences.tsv.bz2` as `<code>.tsv.bz2`. Use the
[FLORES-200 devtest parquet](https://huggingface.co/datasets/yash9439/flores200/blob/main/devtest.parquet)
as `flores.parquet`. Preserve the original files under `target/` for
repeatability. A new snapshot requires a separate study.

```sh
"$PY_V2" lab/language_inputs.py
"$PY_V2" lab/language_fit.py spans direct corrected stride dual-direct dual-corrected
python3 lab/language_benchmark.py test verify validation
"$PY_V2" lab/language_report.py --validation
python3 lab/language_benchmark.py flores measure
"$PY_V2" lab/language_report.py
"$PY_V2" lab/language_report.py --check
printf 'Can the same estimator count this question?' |
  python3 lab/language_benchmark.py count --model gpt-5.5
```

The fit reads only `fit`, `formats` and `sentences6` plus the corresponding
source masks. Use `--check` on the fit tasks other than `spans` to verify
the saved weights. The `verify` stage uses the independent encoders from
the earlier panel. Score validation first and keep FLORES separate.
Use an otherwise idle Mac for `measure`. The [language study](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/languages.md)
explains when training both byte alignments helped and where it failed.

### Distribution experiments

Run after the cross-family panel and family-order experiments. The
[adapter study](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/distribution-lab.md) reuses the local CPython
accelerator, the Wasm target and the o200k Fast weights. The count-only
native copy and staging scripts stay under `target/lab/boundary/adapters`.
No package is installed or released. Use a little-endian Mac, CPython
3.13.1 and Node 22.17.0 for the recorded setup.

```sh
python3 lab/adapter_benchmark.py build test
python3 lab/adapter_benchmark.py measure report
python3 lab/adapter_benchmark.py report --check
python3 lab/family_order.py --compact measure report
python3 lab/family_order.py --compact report --check
python3 lab/footprint.py
```

The two measurement commands require an otherwise idle machine.
The footprint inventory requires the local arm64 Python and JS archives
from `scripts/package.py --abi3` and the corresponding accelerated wheel
and native Node archives under the pinned `target/reference/dist`. It also
reads the `dist/v2-preview` crate and native zip snapshot. That snapshot
and the tracked file counts are historical. Future builds can differ in
archive metadata, compression and file size. Compare the recorded
`docs/footprint.json` before refreshing it.

### Multilingual paragraphs and sampling

Run after [language coverage](#language-coverage). Put Martin Thoma's
[WiLI-2018 archive](https://zenodo.org/records/841984) in
`target/experiments/panels/universal/wili-2018.zip`. The input builder
checks its SHA-256. The fit appends only `wiki7` to the earlier calibration
rows and loads physical starts only when the reference spans account for
the full input. `paragraphs7` is a separate test split. The verifier
checks all local counts without loading any Light weights.

```sh
"$PY_V2" lab/world_inputs.py
"$PY_V2" lab/world_fit.py spans corrected direct stride
python3 lab/world_references.py
python3 lab/world_benchmark.py test validation
"$PY_V2" lab/world_report.py validation
python3 lab/world_benchmark.py paragraphs
"$PY_V2" lab/world_report.py accuracy
python3 lab/world_benchmark.py measure time-test
"$PY_V2" lab/world_report.py report
"$PY_V2" lab/world_report.py report --check
"$PY_V2" lab/length_bound.py
printf 'Why is a byte count insufficient?' |
  python3 lab/world_benchmark.py count --model gpt-5.5
```

The validation report fingerprints all 57 new tables and their earlier
controls before the paragraph results are compiled. `--check` on the
fitting commands other than `spans` repeats the optimization and compares
every byte. Use an idle Mac for `measure` and `time-test`. Add `--resume`
to reuse verified whole processes from the same executable. The first
command times the mixed and long contexts on four families. The second
times a seeded subset of 24 paragraphs per language on all 19 exact
families. It verifies every timed prediction against previously saved
counts. See [accuracy, speed and energy](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/world.md).

### Four-byte lookups and application inputs

Start with the multilingual experiments above, the TokenX npm archive and
the pinned [peer source archives](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/peers.md). Put the following
under `target/experiments/panels/external`. [app_inputs.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/app_inputs.py)
checks all file digests.

- Keep [MASSIVE v1.0](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.0.tar.gz)
  as `amazon-massive-dataset-1.0.tar.gz`.
- Save [OASST1 validation](https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/data/validation-00000-of-00001-134b8fd0c89408b6.parquet)
  as `oasst1.parquet`.
- Use [BFCL's pinned data directory](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data).
  Take the six `BFCL_v4_*.json` files listed in `app_inputs.BFCL`.

```sh
"$PY_V2" lab/four_fit.py high middle mini patch
python3 lab/four_benchmark.py test validation
"$PY_V2" lab/four_report.py validation
"$PY_V2" lab/app_inputs.py
python3 lab/app_references.py
python3 lab/four_benchmark.py applications
"$PY_V2" lab/four_report.py accuracy
python3 lab/four_benchmark.py measure
python3 lab/app_peers.py
"$PY_V2" lab/four_report.py report
"$PY_V2" lab/four_report.py report --check
```

Use `--check` for a byte-for-byte refit. Run timing on an idle Mac with
CPython 3.13.1, Node 22.17.0 and Go 1.27.4. The peer runner builds a
temporary offline Go module and sets up pinned Python sources. Native
measurements use the earlier time and CPU energy protocol. See the
[results and limitations](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/four.md).

### Recognizing pieces on short inputs

Start with the previous application study. Keep all inputs under
`target/experiments/panels/external`. In addition to MASSIVE, use
[CLINC150](https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json)
as `clinc.json`, [MBPP](https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl)
as `mbpp.jsonl` and the
[second OASST1 partition](https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/main/data/train-00000-of-00001-b42a775f407cee45.parquet)
as `oasst-more.parquet`. The source and derived files are pinned by SHA-256.

```sh
"$PY_V2" lab/piece_fit.py
"$PY_V2" lab/piece_fit.py --check
python3 lab/piece_benchmark.py test validation
"$PY_V2" lab/piece_report.py validation
"$PY_V2" lab/piece_inputs.py
python3 lab/piece_references.py
python3 lab/piece_benchmark.py requests
"$PY_V2" lab/piece_report.py accuracy
python3 lab/piece_benchmark.py measure
"$PY_V2" lab/piece_report.py report
"$PY_V2" lab/piece_report.py report --check
```

Run `measure` on an idle Mac. The offline builder itself uses only the
standard library, the calibration byte stream and observed starts. Every
terminal is verified after compaction. Keep the byte dictionaries and
per-text outputs private under `target/lab/boundary/pieces`.
See [experiments and limitations](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/pieces.md).

### Command training and Unicode variants

This uses the same sources as the application and piece experiments. The
new training rows come from MASSIVE's train split and synthetic formatting.
The separate test uses development IDs and novel formatting lengths. The
learning code never reads those test counts. All variants use the local
reference revision. Use Python 3.12 for the pinned Unicode expansion.

```sh
"$PY_V2" lab/command_inputs.py
"$PY_V2" lab/command_fit.py spans corrected direct
"$PY_V2" lab/command_pieces.py
"$PY_V2" lab/command_pieces.py --check
python3 lab/command_references.py
python3 lab/command_benchmark.py test validation
"$PY_V2" lab/command_report.py validation
python3 lab/command_benchmark.py challenge
"$PY_V2" lab/command_report.py accuracy
python3 lab/command_benchmark.py measure time-test
"$PY_V2" lab/command_report.py report
"$PY_V2" lab/command_report.py report --check
printf 'Can we count the tokens in this new message?' |
  python3 lab/command_benchmark.py count --model gpt-5.5
```

Use `--check` with the fitting tasks other than `spans` to refit in memory
and verify the saved tables. The command runner reads the fitted tables and
prints estimates from the compared methods. The timed commands require an
idle Mac. They run four representative families on previous validation
inputs and all 19 on the held-out commands and formatting. The
[study](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/commands.md) gives the tradeoffs and observed failure cases.

### JavaScript windows

Start with the adapter, mixed panel, long context and TokenX setup above.
These experiments do not alter the existing browser or Node packages.
Use CPython 3.13.1 with the same tiktoken cache and Node 22.17.0.

```sh
python3 lab/adapter_benchmark.py build test
node --check lab/staged.mjs
node --check lab/staged_worker.mjs
python3 lab/staged_benchmark.py test
python3 lab/staged_benchmark.py measure
python3 lab/staged_benchmark.py report
python3 lab/staged_benchmark.py report --check
```

Run `measure` on an idle Mac. Independent span reconstruction and
the full-string Wasm control check byte counts and estimates.
See [window results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/staged.md).

### Incremental counts

Start with the command fits, the pinned independent encoders and the
512, 8k and 128k contexts from the energy study. Use CPython 3.13 with the
tokenizer cache for the audit. On an idle Apple silicon Mac run

```sh
python3 lab/stream_benchmark.py prepare test
python3 lab/stream_benchmark.py audit
python3 lab/stream_benchmark.py measure
"$PY_V2" lab/stream_benchmark.py report
"$PY_V2" lab/stream_benchmark.py report --check
```

The audit checks every cumulative count, including the exact reference.
`--resume` validates existing input, weights and executable hashes on
restart. Keep all prefixes in ignored storage. Only the aggregate
[streaming results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/stream.md) and checksums are tracked.

### Six-byte contexts

Use the command calibration and starts above. The 19 exact families
share the same 785,258 training rows. No evaluation texts are added.
The loader checks SHA-256 for each split. Keep the fitted tables under
`target/lab/boundary`. The two preview files per family are named
`command-corrected-<family>.bin` and `six-delta-<family>.bin`.
[preview_parameters.json](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/preview_parameters.json) pins their contents.

```sh
"$PY_V2" lab/six_fit.py deep tag plain
"$PY_V2" lab/delta_fit.py
"$PY_V2" lab/trio_fit.py
"$PY_V2" -m unittest discover -s lab -p 'test*.py'
python3 lab/six_benchmark.py test validation
"$PY_V2" lab/six_report.py validation
python3 lab/six_benchmark.py measure
"$PY_V2" lab/six_report.py report
"$PY_V2" lab/six_report.py report --check
```

The three fitters accept `--check` to refit and verify stored parameters.
The benchmark runs in its own crate and checks all reused controls.
Run timing alone on an idle Mac. See the [six-byte comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/six.md).

### Private Rust preview

After training, only the two files for the selected family are needed.
No reference checkout, tokenizer or network is needed to assemble the
counter. This step uses Python's standard library and Cargo. Tests include
the `wasm32-unknown-unknown` library target. The optional archive command
checks an explicit file list and compiles a separate consuming program
from the unpacked source. Keep the archive local while the experiments and
data review continue.

```sh
python3 lab/preview.py --family o200k --test
python3 lab/preview_archive.py --family o200k
printf 'Estimate a document.' | target/lab/preview/o200k/target/release/light-preview
```

See [the Rust and CLI guide](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/preview.md). The benchmark consumes
the same `preview.rs` as the standalone crate.

### Independent transfer panel

Download the following upstream files into
`target/experiments/panels/external`. [transfer_inputs.py](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/transfer_inputs.py)
verifies the file contents, samples by source ID, removes duplicate
and overlapping passages and holds all retained texts out of training.

- Save [Aya human evaluation](https://huggingface.co/datasets/CohereLabs/aya_evaluation_suite/resolve/e69f652e99144bf9e5019caa6c940fa1e9a24ba3/aya_human_annotated/test-00000-of-00001.parquet) as `aya.parquet`.
- Save [UltraChat 200k SFT test](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/resolve/8049631c405ae6576f93f445c6b8166f76f5505a/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet) as `ultrachat.parquet`.
- Save [GitHub REST API description](https://raw.githubusercontent.com/github/rest-api-description/38eaa94c7f7a337dc780266c49e85ab360bc52d2/descriptions/api.github.com/api.github.com.json) as `api.github.com.json`.
- Save [XNLI in all languages](https://huggingface.co/datasets/facebook/xnli/resolve/b8dd5d7af51114dbda02c0e3f6133f332186418e/all_languages/test-00000-of-00001.parquet) as `xnli.parquet`.

Run the steps below after setting up the earlier long-context groups,
six-byte comparison and peer archives. `freeze` records the actual binary,
parameters, code hashes and outputs on the earlier validation sets.
The new source never enters the fitters. `accuracy` and `report` both
check the freeze before computing metrics.

```sh
"$PY_V2" lab/transfer_inputs.py
python3 lab/transfer_references.py
python3 lab/transfer_references.py --long
python3 lab/transfer_benchmark.py test previous
"$PY_V2" lab/transfer_report.py freeze
"$PY_V2" lab/transfer_report.py freeze --check
python3 lab/transfer_benchmark.py transfer
"$PY_V2" lab/transfer_report.py accuracy
python3 lab/transfer_benchmark.py measure peers
"$PY_V2" lab/transfer_report.py report
"$PY_V2" lab/transfer_report.py report --check
```

Run `measure` and `peers` on an idle Mac with the previously pinned
runtimes and caches. Only aggregate results are exported. See the
[transfer test](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/transfer.md) for decision rules and caveats.

### Fitting from totals

After the command, six-byte and transfer steps, use the same pinned
calibration rows to fit predictors without token span data. Only the
comparison to a neighboring route and the table blend use the 512-probe
subsample. The full totals-only fits use all 785,258 rows. The two
evaluations use the existing mixed and transfer panels as validation.

```sh
"$PY_V2" lab/route_fit.py counts delta blend
"$PY_V2" lab/route_fit.py counts delta blend --check
"$PY_V2" lab/route_report.py
"$PY_V2" lab/route_report.py --check
```

The [comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/routes.md) separates accuracy on 19 independently
checked tokenizers from agreement with seven proxy estimates. The files
with prefixes `proxy-` and `blend-` never enter the Rust preview.

### Archived request totals

Prepare the reference and the route experiments first. Print the pinned
source list with `python3 lab/recorded.py --sources`. Save each URL to its
tab-separated relative path under
`target/experiments/panels/external/reading`. The script checks file
hashes before parsing. The two upstream Python files are data only.
Use CPython 3.13.1 and the earlier tiktoken cache.

```sh
python3 lab/recorded.py --check-inputs
python3 lab/recorded.py
python3 lab/recorded.py --check
```

This [archive replay](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/recorded.md) uses historical usage logs.
It never contacts a model provider or submits a prompt. The compiled Rust
audit runner sees only the texts and the private parameters. The Python
side compares results to the verified historical counts.

### Packed lookups

Use the previous command, six-byte and transfer inputs. The compiled
code checks four alternative group sizes against the frozen Balanced
implementation. This is validation on previously scored groups.

```sh
python3 lab/fold_benchmark.py test
"$PY_V2" lab/fold_fit.py suffix fold
"$PY_V2" lab/fold_fit.py suffix fold --check
python3 lab/fold_benchmark.py validation
"$PY_V2" lab/fold_report.py validation
"$PY_V2" lab/fold_report.py validation --check
python3 lab/fold_benchmark.py measure
"$PY_V2" lab/fold_report.py report
"$PY_V2" lab/fold_report.py report --check
```

Run the meter on an idle Mac. The [packed table comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/fold.md)
includes two variants with a 2 KiB payload cap. The frozen preview and
its parameters stay separate.

### Preview and attachment metadata

After the [metadata](#media-metadata), [private preview](#private-rust-preview)
and panel steps, recheck all supported processor fixtures through both
modes and rerun the mixed image and audio validations. This uses the
local Gemma 4, Llama 4 and o200k builds.

```sh
python3 lab/preview_media.py
python3 lab/preview_media.py --check
```

### Technical holdout

Use the packed and transfer builds and calibration tables. Download these
four pinned files into `target/experiments/panels/external/practical/`
under the linked filenames. The generator checks SHA-256 before reading.

* [swe.parquet](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/c104f840cc67f8b6eec6f759ebc8b2693d585d4a/data/test-00000-of-00001.parquet)
* [sql.parquet](https://huggingface.co/datasets/xlangai/spider/resolve/0c350918f3f29ec754f1181c65cdce76cd6c133c/spider/validation-00000-of-00001.parquet)
* [science.parquet](https://huggingface.co/datasets/BeIR/scifact/resolve/b3b5335604bf5ee3c4447671af975ea25143d4f5/corpus/corpus-00000-of-00001.parquet)
* [hermes.json](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1/resolve/dae3e1d28cfbcf4b915c04ea1e072030529b4bda/json-mode-agentic.json)

```sh
"$PY_V2" lab/practical_inputs.py
python3 lab/practical_references.py
python3 lab/practical_benchmark.py freeze
python3 lab/practical_benchmark.py score
"$PY_V2" lab/practical_report.py scores
python3 lab/practical_benchmark.py measure
"$PY_V2" lab/practical_report.py report
"$PY_V2" lab/practical_report.py report --check
```

This [test](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/practical.md) keeps source row IDs for the bootstrap.
Once the results informed the calibration experiment below, all of these
examples became validation inputs. No evaluation text enters a fit.

### Preview bindings

For a single input comparison, use the [local preview helper](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/preview.md#try-it-in-the-prepared-checkout).
It reads the same pinned family tables as the Rust preview and needs
the Cargo lockfile in the isolated reference export. Include
`--reference` to also run the pinned tokenizer.

After the transfer benchmarks, use the same CPython 3.13.1, Node 22.17.0
and Mac toolchain, including the Rust Wasm target. The following creates
private versions of the existing adapters under
`target/lab/boundary/bridge`. It loads the verified o200k preview tables
and checks valid and invalid inputs, metadata and agreement with Rust.
There is no change to the packages in `bindings/`.

```sh
python3 lab/bridge_benchmark.py build test
python3 lab/bridge_benchmark.py measure report
python3 lab/bridge_benchmark.py report --check
```

The [measurements](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/bridge.md) distinguish pre-existing strings,
UTF-8 buffers, freshly decoded Python strings and prevalidated buffers
already inside Wasm memory. Use an idle host for all measurements.

### Synthetic queries and unseen titles

First generate all earlier calibration and evaluation inputs, including
the technical panel. The query generator uses their normalized content
only to exclude duplicates and overlapping passages. It never connects
to a database. It labels synthetic text locally with the pinned reference.

```sh
"$PY_V2" lab/query_inputs.py
"$PY_V2" lab/query_fit.py spans fast balanced extra pieces
"$PY_V2" lab/query_fit.py fast balanced extra pieces --check
```

The additional `query-` tables are private experiments. The `extra`
step leaves the existing Fast parameters fixed. The dictionaries under
`target/lab/boundary/queries/` come only from aligned calibration
pieces, with the same NFC additions as before. Keep them local.

Use the following evaluation files under
`target/experiments/panels/external/transfer13/`. Only their contents
as text are used. The two SQL sources supply queries in different styles.

* [bird.jsonl](https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/5b256b5a9c17478f06ed6912612e9a14d17065c8/data/mini_dev_sqlite.jsonl)
* [gretel.parquet](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql/resolve/740ab236e64503fba51be1101df7a1be83bf455d/synthetic_text_to_sql_test.snappy.parquet)
* [scidocs.parquet](https://huggingface.co/datasets/BeIR/scidocs/resolve/acebceec772628c6679d76d6cff30ad517d17f4e/corpus/corpus-00000-of-00001.parquet)

```sh
"$PY_V2" lab/query_test_inputs.py
python3 lab/query_references.py
python3 lab/query_benchmark.py test freeze validation
"$PY_V2" lab/query_report.py validation
python3 lab/query_benchmark.py score
"$PY_V2" lab/query_report.py scores
python3 lab/query_benchmark.py measure
"$PY_V2" lab/query_report.py report
"$PY_V2" lab/query_report.py report --check
```

The [study](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/queries.md) uses a new input manifest, independent
labels, a snapshot of all scoring parameters and a fixed set of
comparisons. The validation stage checks agreement on the prior
workloads first. The timing stage compares a subset of four families.

### Prefix matching and bounded dictionary scans

Run these after the synthetic query experiment. They use its frozen
inputs, dictionaries and controls. The Rust tests cover variable prefix
lengths, collisions, NULs and fractional coverage of pieces at either
end of an interior window.

```sh
python3 lab/jump_benchmark.py test validation
"$PY_V2" lab/jump_report.py validation
python3 lab/jump_benchmark.py measure
"$PY_V2" lab/jump_report.py report
"$PY_V2" lab/jump_report.py report --check
```

The [analysis](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/windows.md) checks equality with the control
dictionary on all inputs, before any timing. It includes changes caused
by fingerprint collisions and by switching estimators at fixed lengths.

### Training with titles and table definitions

Use the pinned [public Daily Papers JSON](https://huggingface.co/datasets/hysts-bot-data/daily-papers/resolve/6a0392e73604480054ed684c1343d4149c15682d/data.json)
as `target/experiments/panels/external/new/papers.json`. Only the title
field is used. The other examples are generated locally. The overlap
filter includes the full syntax and science test above. All previous
inputs must be staged before generating this calibration extension.

```sh
"$PY_V2" lab/technical_inputs.py
"$PY_V2" lab/technical_fit.py spans fast balanced extra
"$PY_V2" lab/technical_fit.py fast balanced extra --check
"$PY_V2" lab/stencil_fit.py ahead behind every rim outer case
"$PY_V2" lab/block_fit.py plain tag direct
python3 lab/stencil_benchmark.py test validation
"$PY_V2" lab/stencil_report.py validation
"$PY_V2" lab/stencil_report.py validation --check
python3 lab/stencil_benchmark.py measure
"$PY_V2" lab/stencil_report.py report
"$PY_V2" lab/stencil_report.py report --check
```

The first fit generates 19 families. The alternate projections and
two-pair corrections start with six. Use `--group rest` for the other
13 families after choosing a layout. The [layout checks](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/stencil.md)
compare independent Python sums and Rust counts on the same calibration
tables. All of the panels in this step are validation data.

For a prepared checkout, `python3 lab/preview.py --revised --test`
checks and builds the two-mode o200k revision. The revised tables have
a separate [hash manifest](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/revised_parameters.json), build directory
and archive path. Use `python3 lab/preview_archive.py --revised` for
the local source archive. Select another family with `--family`.

### Independent programming, SQL and translation test

Use the files below under `target/experiments/panels/external/final/`.
The [reader](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/field_inputs.py) checks each digest before creating the
panel. These are test inputs only. Keep them and all raw counts local.

* [corpus.jsonl](https://huggingface.co/datasets/mteb/cqadupstack-programmers/resolve/339629ee116f204b54b1cfd50b9084199a6d415c/corpus.jsonl)
* [sql.json](https://huggingface.co/datasets/b-mc2/sql-create-context/resolve/9d80a6a118b838d9defc3798d659a54a2ac2ff37/sql_create_context_v4.json)
* [PAWS-X test splits](https://huggingface.co/datasets/google-research-datasets/paws-x/tree/4cd8187c404bda33cb1f62b49b001115862acf37)
  from `LANG/test-00000-of-00001.parquet` for `de en es fr ja ko zh`.
  Save each as `LANG.parquet`.

Run after the technical extension, the six-family pilot and the
[original adapter experiment](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/bridge.md). The adapter build,
measurement and peer commands should use the same Python interpreter.
The reporting steps use the numerical environment. Meter only one
process at a time with other heavy work stopped.

```sh
"$PY_V2" lab/stencil_fit.py behind --group rest
"$PY_V2" lab/block_fit.py plain --group rest
"$PY_V2" lab/stencil_fit.py behind --group all --check
"$PY_V2" lab/block_fit.py plain --group all --check
"$PY_V2" lab/field_inputs.py
python3 lab/field_references.py
python3 lab/field_benchmark.py test adapters freeze validation
"$PY_V2" lab/field_report.py validation
"$PY_V2" lab/field_report.py validation --check
python3 lab/field_benchmark.py score
"$PY_V2" lab/field_report.py scores
"$PY_V2" lab/field_report.py scores --check
python3 lab/field_benchmark.py measure bridge peers
"$PY_V2" lab/field_report.py report
"$PY_V2" lab/field_report.py report --check
```

The [field report](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/field.md) checks the frozen build and tables,
verifies controls against earlier panels, and keeps translations and
related fields together for the paired bootstrap. The two adapters
use the revised o200k parameters. The original adapter test stays
available with its own executable, tables and validation files.

### Reusing both sides of a prompt

The [composition test](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/splice.md) uses existing mixed test
texts as material for synthetic requests. These are validation inputs
only. Run after the mixed test and technical extension. The program
prepares the outer fragments separately, then checks every join order
and a fresh insertion against an unsampled scan. Full tokenizers supply
reference counts and the regular Tocolo baseline.

```sh
python3 lab/splice_benchmark.py test
python3 lab/splice_inputs.py
python3 lab/splice_benchmark.py validation
"$PY_V2" lab/splice_report.py validation
python3 lab/splice_benchmark.py measure
"$PY_V2" lab/splice_report.py report
"$PY_V2" lab/splice_report.py report --check
```

### Multi-family counting

Use the revised tables and the frozen comparison above. The [transposed
scanner](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/columns.rs) groups the inputs for the same lookup across multiple
families. It uses a single set of six-byte fingerprints and checks the
family order before running. The benchmark keeps a separate scalar
copy to validate every output lane. In a deployment the transposed
layout can replace the individual tables for the families in that group.

```sh
"$PY_V2" lab/columns_benchmark.py test assemble validation
"$PY_V2" lab/columns_benchmark.py validation --check
"$PY_V2" lab/columns_benchmark.py measure
"$PY_V2" lab/columns_benchmark.py report
"$PY_V2" lab/columns_benchmark.py report --check
```

See the [results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/columns.md) for single-query model switching
and estimating one prompt on multiple families. The latter times include
materializing all answers. Startup, sorting and transposition are outside
the loop.

### Three and five lookups per block

These [experiments](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/lean.md) keep the technical calibration set
unchanged. The single-lookup baselines use the earlier fitting code with
the same technical inputs. The two new fits jointly solve for coefficients
over two pairs and a shared block correction. Interleaved even and odd
alignments keep separate row boundaries, including empty second phases.

```sh
"$PY_V2" lab/lean_fit.py direct three five
"$PY_V2" lab/lean_fit.py stride --group all
"$PY_V2" lab/lean_fit.py direct three five --check
"$PY_V2" lab/lean_fit.py stride --group all --check
python3 lab/lean_benchmark.py test validation
"$PY_V2" lab/lean_report.py validation
"$PY_V2" lab/lean_report.py validation --check
python3 lab/lean_benchmark.py measure
"$PY_V2" lab/lean_report.py report
"$PY_V2" lab/lean_report.py report --check
```

The benchmark only modifies the private copy of `block.rs`. This
keeps all loop and sampling decisions fixed while varying how a tag
is checked. The Rust tests cover all 16,777,216 combinations of slot
values and incoming tags. The report checks every implementation
against its control and independently recomputes the integer sums
for ordinary unsampled inputs on four panels.

### Structured stress inputs

The [generator](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/structure_inputs.py) uses fixed seeds per source,
target size and repetition. The 720 strings cover 15 categories.
Some generators finish a record or JSON array after reaching the target
size. Run after the field and four-byte block tests, with their frozen
parameters and workers available. The actual [test](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/structure.md)
checks every reference locally and reuses the frozen Rust executables.
These synthetic cases are for testing only.

```sh
"$PY_V2" lab/structure_inputs.py
python3 lab/structure.py reference score
"$PY_V2" lab/structure.py report
"$PY_V2" lab/structure.py report --check
```

### Decimal digit checks

A [stress failure](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/structure.md) motivated a narrow rule for
GLM-4 and GLM-5. The [comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/numbers.md) keeps both
implementations. The [overlay](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/numerals.py) touches only the private
copy and rejects an unexpected original implementation. The tests
exercise whole text, interrupted runs, every streaming split used
by the worker and both fragment association orders. All 19 families
also get a separate tokenizer reference. This input set is validation.

```sh
python3 lab/number_benchmark.py test
python3 lab/number_inputs.py
python3 lab/number_benchmark.py score
"$PY_V2" lab/number_benchmark.py report
"$PY_V2" lab/number_benchmark.py report --check
```

### Adjacent fingerprint rows

The [second multi-family experiment](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/rows.md) starts from the
verified transpositions and checksums in the multi-family test. It
changes only the arrangement of the six-byte lookup and the width of
the accumulator in the inner loop. The [assembly](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/rows_benchmark.py)
reuses the exact original sampling, run handling, edge and rounding
code. The timed loop includes computing and materializing every
answer. Rearranging the data happens before timing.

```sh
"$PY_V2" lab/rows_benchmark.py build test
"$PY_V2" lab/rows_benchmark.py test --check
"$PY_V2" lab/rows_benchmark.py measure report
"$PY_V2" lab/rows_benchmark.py report --check
```

### Go caller on the Kimi family

The [Go comparison](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/kimi.md) requires the pinned TokenEstimate
source, Go with cgo, a C compiler, macOS arm64 for the current library
linking and meter, and the original Rust, field and mixed runs. All
new files are built in `target/lab/boundary/go-kimi`. A private copy
of the existing Go adapter checks each string. The [additional helper](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/kimi/light/scalar.go)
can also accept an immutable string wrapped after validating it in Go.
Do not pass arbitrary strings to the trusted UTF-8 ABI.

```sh
python3 lab/kimi_bridge.py build test
python3 lab/kimi_bridge.py test --check
python3 lab/kimi_bridge.py measure report
python3 lab/kimi_bridge.py report --check
```

### Synthetic training and independent confirmation

Run after the technical extension, verified field panel, four-byte
block fits, structured stress test and decimal investigation. The
[training generator](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/machine_inputs.py) uses only a synthetic grammar,
seeded formatting and random values. The overlap filter sees the
prior tests only for exclusion. Generate training first. We check for
overlap again when building the independent test.

Use these three pinned files under `target/experiments/panels/external/confirm/`
for evaluation only. The [reader](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/confirm_inputs.py) verifies the
SHA-256 of each.

* [math.jsonl from MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl)
* [stripe.json from the Stripe OpenAPI specification](https://raw.githubusercontent.com/stripe/openapi/5c8a12aa590678845b5c19de47378aa099ff78bf/openapi/spec3.json)
* [emoji-test.txt from Unicode 16](https://www.unicode.org/Public/emoji/16.0/emoji-test.txt)

```sh
"$PY_V2" lab/machine_inputs.py
"$PY_V2" lab/confirm_inputs.py
python3 lab/machine_pins.py --check
python3 lab/confirm_references.py
"$PY_V2" lab/machine_fit.py spans fast
"$PY_V2" lab/machine_fit.py anchor balanced extra blocks
"$PY_V2" lab/machine_fit.py fast balanced extra blocks --check
python3 lab/confirm_benchmark.py parameters --check
python3 lab/confirm_benchmark.py test freeze validation
"$PY_V2" lab/confirm_report.py validation
"$PY_V2" lab/confirm_report.py validation --check
python3 lab/confirm_benchmark.py score
"$PY_V2" lab/confirm_report.py scores
"$PY_V2" lab/confirm_report.py scores --check
python3 lab/confirm_benchmark.py measure
"$PY_V2" lab/confirm_report.py report
"$PY_V2" lab/confirm_report.py report --check
```

The anchor task reproduces the earlier six-family block tables without
writing them. The extra task keeps the revised Fast table fixed and
relearns only the longer correction. The primary candidates replace both
tables. We verify raw text counts and hash the generated inputs, tables,
sources and executable before collecting the candidate predictions.
The report checks that changing only the numeric route leaves all other
families unchanged. The two new ways to read each six-byte correction
must leave every estimate unchanged. The bootstrap resamples math
problems with their solutions, and separates API and emoji inputs.

In a prepared checkout the optional candidate uses its own directory.

```sh
python3 lab/machine_preview.py --family o200k --test
printf 'hello' | python3 lab/try_preview.py --candidate --reference
python3 lab/preview_archive.py --family o200k --candidate
python3 lab/preview_media.py --revised
python3 lab/preview_media.py --candidate
python3 lab/preview_media.py --revised --check
python3 lab/preview_media.py --candidate --check
```

Only the two shared scoring tables are embedded in a candidate
archive. Block, length-switch and residual-only experiments stay in
the lab. See [comparison results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/confirm.md).

### Intact documents and progressive samples

Run after the [confirmation test](#synthetic-training-and-independent-confirmation)
and the [Kimi definition check](#go-caller-on-the-kimi-family). Place the
[pinned LongBench data.zip](https://huggingface.co/datasets/zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/data.zip)
at `target/experiments/panels/external/contexts/longbench.zip`. Keep
the archive and document bodies local. The [reader](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/document_inputs.py)
checks its SHA-256 and draws 128 contexts per source before exclusions.
The [independent verifier](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/document_references.py) pins the resulting
text, annotations, groups and exclusions.

```sh
"$PY_V2" lab/document_inputs.py
python3 lab/document_references.py
python3 lab/document_benchmark.py test freeze validation
"$PY_V2" lab/document_report.py validation
"$PY_V2" lab/document_report.py validation --check
python3 lab/document_benchmark.py freeze --check
python3 lab/document_benchmark.py score
"$PY_V2" lab/document_report.py scores
"$PY_V2" lab/document_report.py scores --check
python3 lab/document_benchmark.py measure
"$PY_V2" lab/document_report.py report
"$PY_V2" lab/document_report.py report --check
```

The [worker](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/document_bench.rs) checks nested stratification, unchanged
counts at the maximum budget and agreement with Fast at 2 KiB. Budget
diagnostics run outside the timing loop. The [report](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/document_report.py)
uses a bootstrap stratified by source with the same resampled documents
for every family and every method. The 19 timing comparisons use
the same prompts and IDs as accuracy. See [document results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/documents.md).

### Candidate bindings and other libraries

Finish the confirmation and intact document studies first. Use the
same peer installations and runtimes as the [field test](#independent-programming-sql-and-translation-test).
The [driver](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/client_benchmark.py) builds an isolated macOS arm64 ABI
library, CPython accelerator and Wasm module. It compares returned
counts to the frozen Rust timing runs before measuring them.

```sh
python3 lab/client_benchmark.py build test
python3 lab/client_benchmark.py test --check
python3 lab/client_benchmark.py measure report
python3 lab/client_benchmark.py report --check
```

The same input files feed all adapters. The reference family is
o200k for Python and Node, Kimi K2.6 for the Go peer. The
[results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/clients.md) separate stored lengths, conversion,
verification and reuse. Run timing jobs in sequence on an idle machine.

### Han character and pair estimates

These [tests](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/han.md) use the same calibration and pinned
reference as the candidate. The probe worker needs all 19 verified
tokenizers locally. It constructs a fresh pair table per family under
`target/lab/boundary/han`. The pair bits come from synthetic queries.
The frequencies and both linear fits come only from the earlier
training texts. The reading evaluation uses LongBench from above and
these files in `target/experiments/panels/external/han`.

| File | Original |
| --- | --- |
| `jsquad.json` | [JSQuAD v1.3 validation](https://raw.githubusercontent.com/yahoojapan/JGLUE/6f071c09316baae89c3d083a90985b4b1cb9968c/datasets/jsquad-v1.3/valid-v1.3.json) |
| `cmrc.json` | [CMRC 2018 development](https://raw.githubusercontent.com/ymcui/cmrc2018/c0eb1b6ba219847457e6af3180da722bbeb656af/squad-style-data/cmrc2018_dev.json) |
| `reading.json` | [C3 mixed development](https://raw.githubusercontent.com/nlpdata/c3/1f41682ebb684d63afe7c583c8f38e137fc8a826/data/c3-m-dev.json) |
| `dialogue.json` | [C3 dialogue development](https://raw.githubusercontent.com/nlpdata/c3/1f41682ebb684d63afe7c583c8f38e137fc8a826/data/c3-d-dev.json) |

The [reader](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/han_inputs.py) checks their hashes and excludes previous
texts including the document suite. Keep all corpora and probes local.

```sh
python3 lab/han_fit.py test
"$PY_V2" lab/han_fit.py training
"$PY_V2" lab/han_fit.py training --check
"$PY_V2" lab/han_fit.py probes fit parameters
"$PY_V2" lab/han_fit.py probes fit parameters --check
"$PY_V2" lab/han_inputs.py
python3 lab/han_benchmark.py pins --check
python3 lab/han_benchmark.py references
python3 lab/han_benchmark.py freeze validation
"$PY_V2" lab/han_report.py validation
"$PY_V2" lab/han_report.py validation --check
python3 lab/han_benchmark.py freeze --check
python3 lab/han_benchmark.py score
"$PY_V2" lab/han_report.py scores
"$PY_V2" lab/han_report.py scores --check
python3 lab/han_benchmark.py measure
"$PY_V2" lab/han_report.py report
"$PY_V2" lab/han_report.py report --check
```

Validation checks the earlier suites. The score command opens the
reading comparison. The [report](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/han_report.py) verifies the routed
outputs against the original candidate when routing is disabled, the
reference counts against the separate tokenizers and timing counts
against the saved scores. All generated models are private lab files.

### Direct, Stride and disjoint four-byte estimates

Use the earlier world, command, four-byte and candidate tables plus
all nine validation panels listed in [the driver](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/quad_benchmark.py).
The [new fit](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/quad_fit.py) uses the same 894,014 training rows for
each of five designs. Individual training jobs are independent. The
commands below fit one layout at a time to limit memory use.

```sh
python3 lab/quad_benchmark.py test
for layout in direct stride patch flank quad
do
    "$PY_V2" lab/quad_fit.py "$layout"
    "$PY_V2" lab/quad_fit.py "$layout" --check
done
python3 lab/quad_benchmark.py freeze score
"$PY_V2" lab/quad_report.py validation
"$PY_V2" lab/quad_report.py validation --check
python3 lab/quad_benchmark.py measure
"$PY_V2" lab/quad_report.py report
"$PY_V2" lab/quad_report.py report --check
```

The [audit](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/quad_report.py) rebuilds short ordinary inputs with the
Python table layout and compares them with the Rust counts. Other
checks cover padding, run shortcuts and sampling. Time is compared
within each panel and family. See [results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/quad.md).

### Sampling corrections at a lower rate

Use the fixed document suite plus the earlier assembled contexts at 8k
and 128k tokens. All methods borrow the unchanged candidate tables.
The [sampler](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/multirate.rs) also has a method that scores every byte,
to measure how much error remains when there is no sampling.

```sh
python3 lab/multirate_benchmark.py test freeze score
"$PY_V2" lab/multirate_report.py validation
"$PY_V2" lab/multirate_report.py validation --check
python3 lab/multirate_benchmark.py measure
"$PY_V2" lab/multirate_report.py report
"$PY_V2" lab/multirate_report.py report --check
```

The [report](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/multirate_report.py) checks the fixed-budget estimates
against the earlier workers, reconstructs sampled scores from every
pair of selected long inputs using Python and reports intervals for
paired differences. These are [validation results](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/docs/research/multirate.md).

### Catalog of candidate archives

The private archive builder can assemble every independently verified
family. Run after generating the machine parameters. Each family gets
its own source tree, lockfile, verified parameters, usage example and
ZIP checksum. The builder extracts and tests the package, then imports
it as a path dependency in a second project. No network access or
reference tokenizer is needed by an extracted package.

```sh
python3 lab/preview_catalog.py build
python3 lab/preview_catalog.py check
```

The [catalog script](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/preview_catalog.py) writes `CANDIDATES.md` and
`candidates.json` under `dist/research`. Use `index` to recreate the
catalog after building all the archives individually. The check
compares every archived file against the current prepared sources,
including this calibration guide. It rejects any missing or extra
file. Build outputs and the catalog are local.

### Unified v3 tables (TLV3 v5)

The standalone, zero-dependency Rust trainer [train_v3.rs](https://github.com/tocolo-dev/tocolo-light/blob/v0.1.0/lab/train_v3.rs)
rebuilds the `TLV3` v5 `src/v3/shared.bin` and `src/v3/families.bin` tables
from the eight v2 calibration splits, boundary starts, agent training rows,
repeat rates, and existing 4-way `Words128K` index. It uses 32-bit Fibonacci
hashing (`0x9e37_79b9`) on both `Four64` and `ShortTri32`, all-26 tag
selection with 32,768 reserved top-frequency 4-grams, and co-adapted
`ShortTri32` training (`2.5x` on `<=192 B` word misses, `1.5x` on `193..512 B`
stride-2 rows).

```sh
rustc --edition 2024 -C opt-level=3 lab/train_v3.rs -o target/train_v3
target/train_v3 \
  --v2-dir target/lab/v2 \
  --boundary-dir target/lab/boundary \
  --agent-dir "$AGENTLAB_DIR" \
  --proxy-dir "$ALL26_PROXY_DIR" \
  --rates "$RATES_BIN" \
  --words-dir src/v3 \
  --out-dir src/v3 \
  --check
```
