# Running the verification suite

Run these commands from the repository root. Counting is exercised through the released Rust core, native bindings, and browser packages. Network access is used to provision reference files or install packages. The process that runs the tokenization comparisons is given an OS network sandbox.

The [original December 11 report](RESULTS.md) records the pre-integration candidate. For subsequent changes see the [issue register](ISSUES.md). Use the receipt matching the commit being shipped.

[Live probes](../docs/live-verification.md) use a separate, opt-in script. Plan a budget before using provider credentials. Neither the release suite nor pull-request checks need a billable provider account.

## Release prerequisites

Run `python3 scripts/verification/release_identity.py --candidate` with a complete local tag history before cutting a release. The tool checks package versions, Go module and C ABI majors, and local version-tag collisions. Confirm registry ownership and the canonical Go import path independently. Use matching root and nested Go tags on the same commit. Never repoint an existing public tag.

The release suite runs the [shared case pack](../scripts/verification/common.py) across twelve consumers, including both WASM variants, the FFM and JNA JVM builds and .NET. Each JVM build also runs a Kotlin application. The native CI matrix installs the actual wheel and Node archives and builds all three managed packages against the standalone library from each platform’s ctypes wheel. Its Python job runs mypy against annotations and executable imports. The [narrow exception list](bindings/python-stubtest.txt) covers the checker’s handling of literal and dictionary type aliases. The [runtime example](bindings/python-types.py) also checks alias identity. A local run does not establish Windows or manylinux compatibility. Match the sixteen OS-specific receipts in the release workflow before publication.

Package tests select archives for the manifest version. Older versions may stay in `dist/`. If several native builds of the current version are present, keep one host build in the directory while running the local consumer tests. For C header changes, check generated Python, Node and Ruby declarations with `python3 scripts/generate_abi.py --check` in a checkout with Clang installed.

## Local commands

```sh
python3 scripts/verification/run.py prepare-pr pr
python3 scripts/verification/run.py prepare nightly
python3 scripts/verification/run.py release
```

`prepare-pr` downloads the reviewed [PR models](../scripts/verification/run.py), including the Voxtral TTS artifact under its own noncommercial terms. Reranker checks reuse identical bytes from the Qwen3-8B source where applicable. Hosted CI selects a small list of scalar chat templates with `TOCOLO_TEST_SCALAR_MODELS` and excludes the separate noncommercial Audio Flamingo test. The local release profile clears that filter, checks the complete scalar fixture and requires Kanana 2 embedding budget and streaming results. Review the [pinned licenses](../data/artifacts.json) before provisioning assets.

The first command resolves every catalog identifier on an empty cache and exercises the fitting-word, sampled-admission, Gemini SDK, multimodal processor and context-limit contracts. The nightly profile checks every catalog row and effective artifact configuration on default and optional-HF builds, plus dated public provider measurements. The release profile also runs the Rust feature/test matrix, builds distributions, installs them in a separate consumer directory, reruns package contracts, tests deliberate code changes and captures a performance baseline. Individual lane names can be passed in any order. Running `prepare` once allows subsequent offline counting runs. To estimate the disk space for tokenizer files, count each digest once. The pull request lane provisions the IDs listed in `PR_MODELS` in [the verifier](../scripts/verification/run.py). Test new prompt and pair fixtures with just that subset before relying on a full local cache. A partial cache is sufficient for applications that only need a few checkpoints.

```sh
python3 -c 'import json; print(sum({v["sha256"]: v["bytes"] for v in json.load(open("data/artifacts.json")).values()}.values()), "bytes")'
```

The weekly profile runs provider comparisons, mutation tests and benchmarks. It also checks two live Qwen processor configurations and the Google SDK tokenizer source against the frozen references. A change or an unavailable source requests review. Run this separately with `python3 scripts/verification/run.py drift` after preparing references. The release decision uses immutable references.

After building the WASM archives, the optional `browser` lane runs the installed full and slim distributions in a fresh Chromium profile. Set `TOCOLO_CHROME` for a custom browser path. The lane installs a lockfile-pinned Playwright Core driver into a temporary directory with npm lifecycle scripts disabled. No browser download is needed. Both archives run offline. The full archive drives a private playground with bundled data, while the slim archive uses the staged Pages loader and separate verified tables. Tests wait for the actual comparison result and exercise the real browser timers. That check covers model quality labels, special-token mode, mobile layout, overflow and stale comparisons after changing an output budget.

The local driver requires Python 3.13 or later, uv, Cargo/rustup, curl and a native toolchain. Install CMake and a C++ compiler for the release check of `ffi,native-spm`. The default library builds without either. Provision `wasm32-unknown-unknown` and the wasm-bindgen CLI matching Cargo.lock for packaging. Install Binaryen for optimized WASM release artifacts. The package lane uses Node/npm, Go, Ruby/gem, Swift, C, C++, a 64-bit JDK 22+ and the .NET 10 SDK. Make `java`, `javac` and `dotnet` available on PATH. The JVM build checks the pinned Kotlin compiler and JNA archives in `target/verification/references`. Put the intended Ruby version on PATH. The consumer installs only the candidate gem, with the pinned Fiddle gem available for offline dependency resolution. On macOS with Homebrew, Ruby may be keg-only. The proof lane installs Kani 0.68.0 under the output directory. Anneal additionally requires elan and x86-64 Linux. The driver records individual lane failures and continues. Any failed required contract or changing source tree yields exit status 1.

On macOS the counting sandbox uses `sandbox-exec`. Linux uses a network namespace. On a disposable Ubuntu runner with restricted unprivileged namespaces and passwordless sudo, set `TOCOLO_VERIFY_SUDO_NETNS=1`. The launcher creates the network namespace, clears supplementary groups and drops privileges to the invoking user before starting the consumer. A failed sandbox setup is a failed check. The existing cross-platform CI workflows retain the native Windows, Linux and macOS build jobs. A local Mac clean-package run establishes behavior of its own binaries.

Each invocation writes `summary.json`, `evidence.json.gz` and logs under `target/verification/runs/<timestamp>/`. The run captures the Git revision, working-tree content hash, native library and package hashes where applicable, configured features, observed statuses and elapsed time per lane. Give `--out` a dedicated directory for separate jobs. Avoid concurrent invocations against the same cache/output directory. Local raw inputs and tool installations stay under ignored build directories.

```sh
python3 scripts/verification/report.py check target/verification/runs/<timestamp>/evidence.json.gz
python3 scripts/verification/report.py release target/verification/runs/<timestamp>/evidence.json.gz
python3 scripts/verification/report.py month target/verification/runs 2026-12
```

Use the timestamp printed by the runner. `check` requires all release lanes and a clean checkout matching the commit and content digest at both ends of the run. It checks evidence for catalog and artifact coverage, independent references, Rust tests, provider replay, the named proof, mutation detection, consumer cases and performance measurements. If the browser lane ran, its package hashes must match the clean-install results. The check validates local evidence and does not authenticate a third-party report.

`release` renders a human-readable summary even for failed or partial runs. A green setup or PR run covers only the selected checks. Run `python3 -m unittest discover -s scripts/verification` to test these distinctions without downloads.

Use `--maintenance-minutes N` only to record actual human maintenance time. Monthly summaries distinguish unrecorded time from zero. They group source incidents, failing or review-required cases, and slow lanes. On a new model or pin, the inventory expands from the manifests. A missing oracle or an unreviewed reconstruction remains visible until independent evidence is supplied. Preserve minimized failures and their source when retiring duplicated fixtures.

## Testing library consumers

The Rust and Python quickstarts run verbatim against a fresh consumer and the installed wheel, respectively. The release Rust lane checks both the packaged crate with its lockfile and a new, separate consumer of the unpacked source. The latter resolves current dependencies and records its lockfile digest and Unicode versions. The Qwen input `e\u{05c8}\u{0301}` must count as four tokens and fit only at budgets of four or more. Reproduce against the checkout with `TOCOLO_TEST_CACHE=target/verification/assets python3 scripts/verification/fresh_consumer.py`. Network access may be needed to resolve crates. Run Rust 1.91 checks separately from stable builds, check the root, Kani and Python accelerator Cargo lockfiles for advisories, and revalidate Unicode changes against the pinned implementations before adjusting exact dependency versions.

If you previously installed the prerelease Python distribution `tocolo-native`, use a fresh environment. Both distributions install files under `tocolo/`.

On macOS and Linux, build both wheels with `python3 scripts/package_native.py`. Verify a clean installation of each and the native Node package with `python3 scripts/verification/native_install.py dist/*.whl dist/ctypes/*.whl dist/tocolo-native-*.tgz`. On Windows omit `dist/ctypes/*.whl`. The primary wheel on standard CPython for macOS and Linux has a `cp310-abi3` tag. The separate `py3-none` wheel includes the standalone library used by free-threaded Python and by the non-Python tests. See [PyO3’s stable ABI guidance](https://pyo3.rs/latest/building-and-distribution/).

The portable receipt binds the Rust crate, both WASM archives, four JVM JARs and the NuGet package to the build revision. The build job checks metadata and hashes. Later jobs require exactly those filenames and bytes before publication. CI also replays the same JDK 25-built Java and Kotlin packages on the other supported JDKs.

The release workflow retests all repaired manylinux wheels (x86-64 and ARM64) and both portable Linux Node archives. It collects sixteen `.install.json` files covering the four platform tools archives, four native Node packages, four ctypes wheels, three ABI3 wheels and the Ruby gem, then runs `python3 scripts/verification/native_install.py --verify DIRECTORY` before checksumming. The check requires matching commits, package names and versions, archive hashes, runtimes, operating systems and architectures. Receipts describe tests run by the build jobs and do not provide independent signatures.

## Multimodal processor comparisons

The [Microsoft and NVIDIA replay guide](../docs/studies/microsoft-and-nvidia.md#reproduce-the-processor-checks) includes the static source workflow, reference versions and input units for the CPU checks.

Run `python3 scripts/verification/run.py prepare-pr contracts` to populate the reference cache and run the comparisons. Repeat `contracts` offline. The report separates successful image, video, audio, PDF and request comparisons from expected input errors. Each row counts cases across routes. Some routes share the same processor.

The [pinned references](references.json) supply revision-specific settings. Each JSON file is SHA-256 checked again before parsing. Qwen uses the reviewed Transformers function described below. GLM replays captured upstream results. The other checks use independently derived examples and arithmetic based on the following sources. They load no remote processor code or model weights.

- **OpenAI** uses [independent integer and rational arithmetic](../scripts/verification/resolution.py) for image grids, tile boundaries, scale ties and size rejections. The reference covers dimensions up to the unsigned 32-bit limit.
- **Gemini** checks the [media estimates](../docs/studies/gemini-media.md) with independent whole-cell searches, generated PDF page dictionaries, fractional durations, audio samples, resolution overrides and tool returns. Agreement with the arithmetic does not measure agreement with hosted input usage.
- **Claude** checks each registered ID against the [published table](https://platform.claude.com/docs/en/build-with-claude/vision) and a descending pixel search independent of the runtime’s binary search. It covers rotations, rounding ties, image headers, two-page PDF text and visual allowances, and combined English and Korean Messages with a cache marker. These are local consistency and formula tests. See [recorded provider comparisons](../docs/studies/claude-messages.md#evidence-and-limits) for request-level errors.
- **Gemma 4 and Llama 4** use 400 captured image replacements from Transformers 5.23.0, including aspect ratios near grid transitions. [Capture script](../scripts/eval/verify_image_processors.py) · [assumptions and sizing](../docs/multimodal.md#language-model-media)
- **Voyage Multimodal 3 and 3.5** use the [SDK 0.6.1 image rules](https://github.com/voyage-ai/voyageai-python/blob/460b08164694d4131eac7044c1f4758a8a54472b/voyageai/_base.py#L260-L309) and each model’s own pixel limits. [Video usage for 3.5](https://github.com/voyage-ai/voyageai-python/blob/460b08164694d4131eac7044c1f4758a8a54472b/voyageai/video_utils.py#L259-L290) drops an odd final frame and divides once per clip. The suite includes clips too short for a complete pair and a 29.97 FPS case. Dimensions and timing refer to submitted media after client optimization.
- **Mistral Multimodal Embed 1B** checks [pixel rounding before grid padding](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B/blob/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff/image_transforms.py). Half-pixel ties distinguish the order. Counts use encoder positions.
- **GLM-4.5V, GLM-4.6V and Flash** check tiny images, aspect ratio and area limits against [GLM-4V](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/glm4v/image_processing_glm4v.py#L53-L85) and [GLM-4.6V](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/glm46v/image_processing_glm46v.py#L51-L83). The [recorded grids](../tests/fixtures/contracts/glm-resize.json) include both processor file digests. To refresh them, review and verify each pinned source, then evaluate each module’s `smart_resize(2, height, width)` with the published defaults. Store the returned dimensions in width-first order, or two nulls for an aspect-ratio error. Both modules must agree. Repeated stills consume one temporal patch.
- **NVIDIA Nano Omni** checks [image and video patch grids](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16/blob/e5e9932441de940c9a62185c870ea5bcd4cd24e2/image_processing.py), [temporal grouping and audio subsampling](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16/blob/e5e9932441de940c9a62185c870ea5bcd4cd24e2/processing.py). Video excludes timestamp labels. Audio counts placeholders.

These comparisons check local units, fidelity labels and processor arithmetic. They do not establish hosted billing parity. When refreshing a pin, review upstream processing logic alongside the JSON, then test any changed boundaries independently before updating expectations.

## Optional calibration

Build the release library with `ffi,parallel`, point `TOCOLO_LIBRARY` at it and set `PYTHONPATH=bindings/python`. The sampling check uses the release tokenizer cache. Both checks work offline once their inputs are cached.

```sh
python3 scripts/verification/sample_intervals.py --output target/intervals.json
python3 scripts/verification/audio_corpus.py --fetch --output target/audio.json
```

The first command exercises periodic, multilingual and sparse inputs with three window sizes. It checks file and memory parity, separates fallbacks, and compares each interval against a full local count. It measures sampling error only. The second command uses curl to cache four [librosa recordings](https://github.com/librosa/librosa/blob/main/librosa/util/example_data/registry.txt) by SHA-256. Omit `--fetch` to disallow downloads. It requires FFmpeg with libopus and libmp3lame. It tests five encodings per recording against independently decoded mono PCM at 48 kHz. WAV, FLAC and Opus must agree, and MP3 allows one token for encoder padding. FFmpeg and the recordings are test inputs only.

The `closed` lane also verifies public [Bedrock](https://github.com/Arize-ai/openinference), [OpenTelemetry](https://github.com/open-telemetry/opentelemetry-python-contrib), [Traceloop](https://github.com/traceloop/openllmetry) and [ReqLLM](https://github.com/agentjido/req_llm) usage recordings. [Pinned URLs and digests](references.json) identify the individual files. It compares plain user input, routed OpenRouter chat requests and completed replies separately and checks provider usage totals before removing reasoning. The gate checks replay completeness. The report includes misses and keeps the observations out of fitting.

The [complex request regressions](../docs/live-verification.md#complex-request-regressions) in the same lane include tool histories, cached prompts, output schemas, media and preflight counts. Each receipt must account for the expected components even when losing one would reduce the total error. The release check verifies these receipts again and requires the default inventory, contracts, closed-model and performance results to identify the same native library. The optional Hugging Face inventory must use its own build.

When refreshing [recordings](references.json), check each direct or routed `expect` against the archived model mapping, endpoint and reported count. The [larger public sample](public-usage.json) covers those files independently. For Nova and Grok, record each observed input or reply count under its source. For complex requests, review the nonempty components in `requires` from the request itself. Keep known error limits separate from those source facts.

For a wider offline check, [replay public usage](../docs/live-verification.md#replay-a-larger-public-sample) with `scripts/verification/public_usage.py`. It verifies the input files against a fixed manifest and reports signed errors by endpoint. The live planner stays outside the release suite.

## Comparing performance

Pull requests compare the base and candidate on one runner with two Rayon threads. They exercise GPT-4o, Qwen4, Qwen3.8 and Claude 5.x, including the local request framing on several hosted model IDs. The [optional x86-64 and ARM64 workflow](../docs/studies/performance-ci.md) adds embedding and speech tokenizers, empty-input controls and a second process with reversed load order. The [paired benchmark](../scripts/verification/compare_performance.py) also accepts two local `ffi,parallel` release libraries. Use the same compiler, feature flags, host, binding and prepared cache for both builds. Pass absolute paths to the shared libraries in baseline and candidate order.

```sh
PYTHONPATH=bindings/python RAYON_NUM_THREADS=2 python3 scripts/verification/compare_performance.py "$BASE" "$CANDIDATE"
```

Use `--extended` for a roughly 330 KiB document with Korean prose, source code and mixed scripts on GPT-4o, Qwen4 and `text-embedding-3-small`. Run with `RAYON_NUM_THREADS=4` and repeat in separate processes with one, eight and the host’s full worker count.

The default output is `target/paired.json`. Differences in full counts, units, methods, quality, budgets or sampled token totals fail the comparison. Five rounds of twelve interleaved pairs alternate the first library, with the same number of calls per trial for both sides. Median and p95 are per-operation batch averages including Python conversion. A concurrent operation counts eight copies using four client threads. The comparison flags a slowdown above 3% in at least three quarters of rounds for investigation. Timing flags are advisory. Repeat flagged cases in fresh processes, including a single-thread run. Measure CPU use and throughput under application concurrency before extrapolating latency gains to a server.

For Python binding costs, install the [accelerated wheel](../docs/examples.md#python--nodejs--typescript) and run `python3 -I scripts/verification/python_speed.py > target/python-speed.json` without library or accelerator overrides. Both clients use the same Rust image. The benchmark alternates measurement order, checks for agreement and reports per-call medians and raw trials. The fresh Unicode case prepares distinct objects outside the timed section. A serial worker is the default. Repeat in separate processes on an idle host before interpreting small differences.

## Reviewing model changes

The [catalog review workflow](../.github/workflows/catalog-review.yml) downloads the public [models.dev snapshot](https://models.dev/api.json). Run it manually in Actions or set the repository variable `ENABLE_CATALOG_REVIEW` to `true` for Mondays at 09:17 UTC. It has read-only repository permissions. Download the `catalog-review` artifact within 14 days for the input, report and license. No automated PR is created.

**Preview locally.** Supply a snapshot file up to 32 MiB. The Python command works offline and now writes only a report. Omitting `--metadata-review` with a snapshot requests a full rebuild that can replace previously verified routes.

```sh
python3 scripts/build_catalog.py snapshot.json --metadata-review target/catalog/review.json
```

- `discovery` lists untracked provider/ID pairs from known providers, direct canonical IDs and additional embedding, reranking and speech listings. It includes source limits, costs and input/output modalities. It can include gateway duplicates. An ID containing “embed” suggests an embedding only when the upstream type is absent. For a smaller queue, try `jq '.discovery[] | select(.kind == "embedding")' target/catalog/review.json`.
- `new_candidates`, `missing_identifiers` and `route_changes` describe the generator projection. These differ from raw listings because of local filters and reviewed pins. `media_gaps` compares input support on matching provider/ID pairs.
- `limits` and `pricing` show per-ID proposals. Pricing here uses integer microdollars per million tokens. Verify the underlying tariff and the correct API independently. Eligibility means only that a change can be selected. Keep explicit overrides, incomplete replacements, ambiguous provider/task changes and changes to existing tier arrays under manual review.

**Apply selected fields.** Run against the same snapshot and unedited report after review. With a downloaded artifact, extract it to `target/catalog` and use `target/catalog/snapshot.json` as input. Replace the sample IDs with approved IDs. Each flag is optional and repeatable. The command verifies both source and baseline digests, recomputes the report and rejects the whole selection if any field is ineligible.

```sh
python3 scripts/build_catalog.py snapshot.json --metadata-review target/catalog/review.json \
  --apply-limits MODEL_ID --apply-pricing OTHER_MODEL_ID
python3 scripts/model_inventory.py
python3 scripts/build_site_data.py
git diff -- data docs site
```

For new IDs use the [scoped checkpoint workflow](../docs/studies/model-gaps.md#protect-existing-routes-during-refresh). Before promoting a model, verify the exact identifier, artifact license, revision, digest, input normalization, special tokens, chat template and media units. Test with an independent implementation or label the result as an estimate. Review the full generator diff, rebuild the inventory and site, synchronize coverage totals and rerun both feature inventories. A catalog match alone cannot establish tokenizer equivalence.

## What each kind of evidence means

- **Catalog and cache.** Every identifier goes through metadata resolution, empty and provisioned construction, strict mode and its advertised operations. Every manifest entry has a runtime metadata check. Rows sharing the pool’s digest/format/chunking/pattern/vocabulary-size key share deep tests. A wrong length and a same-length one-byte corruption exercise integrity independently.
- **Raw text.** The native defaults are compared to pinned HF Tokenizers, SentencePiece, tiktoken, mistral-common or external archived SDK vectors. The corpus includes seeded Unicode text and checked-in edge cases. The [Korean cases](../tests/fixtures/korean_text.json) add natural messages, spacing pairs, decomposed and compatibility jamo, historic letters and invisible characters. They also run through budget and byte-stream checks. For each exact tokenizer configuration from a provider listed in that fixture, the gate also checks 11,172 modern Hangul syllables, their canonical decompositions and 10,773 partially composed forms. For bundled models, the suite checks byte spans and every defined special token under both ordinary and explicit matching policies. It also checks that tokens specific to one encoding stay ordinary in the others. A shrinker retains a smaller failing string. A local reconstruction replay gets its own status. The optional-HF build can still select native engines.
- **Segmentation.** The [budget tests](../tests/budget/segmentation.rs) exercise cache and parallel boundaries at 4 KiB and 64 KiB, including one byte on either side. The inventory compares long Unigram documents and selected BPE control tokens against the pinned tokenizer with automatic markers disabled. It checks whole texts, batches, revisions and byte streams. Shorter cases also check prefix budgets and re-encode each returned chunk. The per-configuration `segmentation_cases` field records these inputs separately from the raw corpus.
- **Budget consistency.** For each distinct installed tokenizer configuration and the additional routes in `BUDGET_MODELS`, compare batched and single counts over the shared text corpus plus decomposed Unicode, control characters and registered markers. Check budgets immediately below, at and above the full count, preserving fitting text during truncation and chunking. This verifies consistency even on estimated routes. The PR subset includes Qwen3 and DashScope. The performance report records early rejection of long text to expose full-input scans.
- **Request, media and budget contracts.** The versioned case pack covers fitting BGE words, exact budget equality, Qwen grids, PDF page units, audio rates, pricing and unresolved remote state. The complete Google SDK traverses its own requests using a locally supplied SentencePiece artifact. Qwen tests run the reviewed `smart_resize` function from a digest-checked Transformers source with the published, revision-pinned checkpoint settings. The cluster of dense bytes in the sampling witness has an independently counted full-input answer.
- **Gateway recordings.** The [hosted comparison guide](../docs/live-verification.md) distinguishes request totals, raw deltas and automatic embedding markers. The offline `closed` lane reads SHA-256-pinned public recordings, checks the decoded request against the recorded JSON and verifies the route, endpoint and response accounting. Treat the repeated embedding input as one distinct text.
- **Provider accuracy.** The reference digest covers the prompt names and observed counts per route. The release checker rebuilds the summaries and changes from integer pairs. [Read the metrics](../docs/live-verification.md#read-and-replay-the-evidence) separately for raw tokenizer counts, structured requests and sampling. The public Messages recordings are regression cases. Preserve source-group separation and keep request fingerprints out of estimator fitting. [Direct provider probes](../docs/live-verification.md#direct-provider-checks) require explicit execution outside this suite.
- **Package parity.** The wheel, native npm package, full and slim WASM tarballs, Ruby gem and C/C++/Go/Swift consumers share expected operations. The [native binding fixtures](../tests/fixtures/binding_contract.json) supply text, image and audio expectations. [Additional operations](../tests/fixtures/contracts/operations.json) cover budgeting, UTF-8 offsets and request semantics. The [direct probes](../scripts/verification/direct_inputs.py) supply offline regression cases for PDF layout and detail, citations, thinking options and reordered tool replies. The installed clients must preserve the estimated quality, component counts and applicable warnings or return the expected platform error. Python, Node, Ruby and WASM compare fast methods with JSON results, including embedded NUL and multibyte text. The compiled consumers link the library from the installed wheel and run the C11, Go, C++ and Swift binding tests. The Ruby smoke suite loads the installed gem. A pinned TypeScript compiler checks a [strict consumer](bindings/typescript.mts) against both installed npm exports offline. The WASM tests assert the PDF method is absent and check documented errors for unsupported operations. The shared matrix covers selected operations. Generic JSON parity alone cannot exercise each typed wrapper’s validation, argument order or lifetime rules. Diagnostic controls are recorded independently of clean-install results.
- **Proof and mutation.** Kani checks production context arithmetic over all `u64` counts and combinations of optional limits. Four targeted mutations run in an isolated source copy. A mutation passes the sensitivity test only if the original passes, the named check detects the change, and restoring the code passes again. The performance lane measures cold-handle and warm operations in a separate process.

## Anneal pilot

The pilot is opt-in. The PR, nightly, weekly and release profiles require neither Anneal nor Lean. The pilot targets `backends::wordpiece::is_chinese_char`. It compiles the original manifest admission code from Google Anneal’s pinned alpha tag and runs it against the actual Tocolo manifest with a positive and a negative control. An unsupported Cargo manifest is an advisory result. Capture, compilation assumptions and a proof receipt are required for a production Lean claim. The independent BERT policy type-checks with Lean 4.35.0, and a default-feature Rust test calls the production predicate for all 1,112,064 Unicode scalar values. [Anneal profile and toolchain requirements](https://github.com/google/anneal/blob/anneal-v0.2.0-alpha.17/docs/alpha.md)

Run `python3 scripts/verification/run.py anneal` on x86-64 Linux. On a Mac, pass an SSH alias for a local x86-64 Linux VM. For example, append `--anneal-guest tocolo-local --ssh-config /path/to/config` to the standalone `anneal` command. The helper cross-compiles a static admission probe and transports the executable, the production manifest and a small driver. The driver creates both control manifests in the guest. The capture and Lean verifier are separate upstream tools. This gate does not issue a receipt for a rejected input.
