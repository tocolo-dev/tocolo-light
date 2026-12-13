# Release verification

The original December 11 run identified a missing Ruby dependency. The gem now declares Fiddle, and the package suite tests dependency resolution in a clean installation. Each run records its source revision, coverage and consumer results. [Original results](../verification/RESULTS.md) · [Running the suite](../verification/README.md) · [Open issues and improvements](../verification/ISSUES.md)

[Run the offline checks](../verification/README.md) to verify the checkout, packages, processor fixtures and archived provider counts. To measure changes on a hosted route, [plan a live comparison](live-verification.md) with explicit spending limits.

## Interpreting accuracy

Check the unit, reference and local quality together. Exact raw text refers to an encoding or checkpoint. A native request can also include estimated wrappers, schemas and media. A sampled estimate has a third reference, the full local count for the same input. The [measurement guide](live-verification.md#read-and-replay-the-evidence) explains one-token and relative tolerances. The [preflight study](studies/direct-preflights.md) shows how a provider's own count can differ from generation usage.

For public diagnostics the offline release suite records the observed count for each named prompt. Preparation commits to the observation set with a digest. The final checker verifies that digest and recomputes the signed errors, size of misses, relative metrics, workload groups and changes from the pinned baseline. Keep the two releases on the same prompts for a paired comparison.

## Release archive identity

Run [Release Artifacts](../.github/workflows/release.yml) manually with `publish` off for a dry run. This checks the packages without creating a draft or uploading to a registry. Pushing a matching version tag still creates a draft. Registry uploads require both the dispatch input and the repository setting.

The builder records the source revision, version and SHA-256 of the crate, both WebAssembly packages, the binary and source JARs for both JVM adapters and the NuGet package in a job output. It checks the embedded manifests, tests the managed packages against the Linux library, verifies the packaged crate and runs Node probes against both staged bundles. A read-only job verifies the downloaded bytes, checks the native installation receipts and regenerates the crate with the same Cargo version. It passes the digest of `SHA256SUMS` separately from the uploaded files.

The tag-only draft and registry jobs each validate the complete file list and digest again. Only the draft job can write repository contents. Only the registry job can request an identity token for npm provenance. Both use the `release` environment, which can require separate approvals. Set the repository variable `ENABLE_REGISTRY_PUBLISH=true` only when registry publishing is intended. The draft includes `portable.json` and `SHA256SUMS`. These checks detect changes between jobs. They depend on a trusted build and do not independently sign its output.

Cargo packages the source again at publication. The [credential provider](../scripts/verification/release_archives.py) checks the [publish request checksum](https://doc.rust-lang.org/cargo/reference/credential-provider-protocol.html) before releasing a token. The earlier verification runs without registry secrets. The upload skips a second build to keep secret-bearing steps separate from dependency build scripts. Refresh action commit pins, the manylinux image digest and Rust and Twine versions together with a dry run. Test archive replacement and the provider protocol offline with `python3 -m unittest discover -s scripts/verification -p test_release_archives.py`.

### Local developer kit

Run `python3 scripts/package_native.py --only standalone` to build a platform ZIP containing the CLI, shared library, headers and notices. Test the unpacked contents with `python3 scripts/verification/native_install.py dist/*.zip`. Set `TOCOLO_LIBRARY` to the extracted library for dynamic bindings. The Ruby gem installs separately and uses the same library.

The release workflow builds developer kits, Python wheels and Node archives for Apple Silicon, Windows x64, Linux x64 (`manylinux_2_28_x86_64`) and Linux ARM64 (`manylinux_2_28_aarch64`, covering AWS Graviton and ARM64 Linux containers). Only a successful native installation receipt qualifies each archive. The workflow tests the portable Ruby gem on macOS.

The regular Node archive still includes its native library. For an offline registry rehearsal after the regular install has populated npm’s cache, run `python3 scripts/package_native.py --only npm` followed by `python3 scripts/verification/split_node.py`. The loader declares exact optional packages for each target. The rehearsal uses the placeholder scope `@tocolo-local` and private manifests. Registry publication stays disabled for these packages. Confirm control of a real scope and verify every target before changing that.

## Historical 2.0.0 development snapshot

The figures in this section describe an earlier test run. For current coverage see the [live catalog summary](coverage.md) and use the [release workflow](../verification/README.md) to generate evidence for a specific commit.

All Rust unit, integration, fuzz/property, CLI, and doc test suites (including the exhaustive 39,850-input Claude sweep, 185-artifact parity suite, multi-tool request profiling, large-document parallel-vs-serial parity, and the documentation example) plus **160/160 native Hugging Face `tokenizer.json` differential parity suites** (`HfBpe`, `HfMetaspaceBpe`, `WordPiece`, `HfUnigram` vs `hf-tokenizers`) passed locally on macOS arm64. All native and WebAssembly binding suites (Python, Node/TypeScript, C++17, Swift, Ruby, and WASM full + slim) passed with ABI v2 validation, and `wasm32-unknown-unknown --no-default-features --features wasm` and `wasm-slim` both compiled with zero warnings.

### Tokenizer fidelity and performance

The portable Rust implementation matched the Google reference on all **7,935** comparisons across the six pinned SentencePiece files. Each file received 148 common, diagnostic and golden inputs, five additional boundary cases, and one contextual example for every user-defined symbol in that vocabulary. The per-file totals differ because the numbers of symbols differ. A separate mixed-Unicode stress run matched on 3,000 generated inputs per artifact.

Both backend builds also reproduced **25,000 of 25,000** archived Gemini 2.5 Pro input counts. This is the Atlas corpus of 5,000 records with five serializations per record. In a warm single-batch replay on macOS arm64, the Rust backend took 6.51 seconds and the C++ reference took 10.58 seconds. A second run against the packaged wheel took 6.60 seconds in Rust and 10.11 seconds with the reference. Those measurements cover the tokenizer and Python binding calls after preparation. [Atlas data and wrapper revisions](studies/reconstruction.md) · [Comparison harness](../scripts/eval/verify_portable_spm.py)

For 1,024 short GPT-4o strings, a warm Python batch call took **0.356 ms**. Returning a rich result per item through the scalar binding took 1.454 ms. The original tagged JSON request path took 3.641 ms. Each measurement is the median of seven runs of ten batches under Python 3.13.1 on macOS arm64. Each batch repeats `["hello", "hello world", "Café 南山", "a\0b"]` 256 times. All three paths returned identical counts.

### Structured request evidence

| Reference | Independent inputs | Result |
| --- | ---: | --- |
| GPT-4o Cookbook examples | 2 | Both public totals matched. The six-message example counts 124, the function definition example 101. The same examples are exercised on three catalog IDs. [Source](https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken) |
| Amazon Ergo checkpoint template | 24 | All matched Amazon's pinned Jinja renderer with its tokenizer. The same fixtures exercise three checkpoint IDs and three hosted aliases. [Fixtures](../tests/fixtures/ergo_chat.json) |
| Google Gen AI SDK | 16 | The suite checks 15 requests and one tool marker. It uses the SDK with SentencePiece on 16 IDs and the same request traversal with a Hugging Face batch encoder on four Gemma 4 routes. These compare local tokenizers. [Hosted usage](live-verification.md#examples-from-real-recordings) can differ. [SDK revision](https://github.com/googleapis/python-genai/blob/d4c3c9efa278a0022392baf8386b0a0e4dec5125/google/genai/local_tokenizer.py) |
| Anthropic Haiku 4.5 Messages | 14 distinct response IDs | All matched recorded input usage from three RubyLLM revisions. Nine were ordinary single-user requests, two included a system prompt, and three contained a user/assistant/user exchange. The three exchanges share user prompts and have distinct assistant replies. [Requests, response IDs and source URLs](../tests/fixtures/anthropic_chat.json) |

To replay the upstream references, supply the pinned Ergo Jinja file and verified cache to `scripts/eval/verify_request_profiles.py` with Python Transformers, Tokenizers and the linked Google SDK revision installed. The fixture-based Rust tests need no SDK installation. All hosted measurements in this release came from public recordings. [Independent SDK replay](../scripts/eval/verify_request_profiles.py)

### Running the checks

```sh
cargo test --locked --release --features cli,ffi,parallel --all-targets -- --include-ignored
cargo test --locked --release --doc
cargo clippy --locked --all-targets --features cli,ffi,parallel -- -D warnings
cargo check --locked --no-default-features --lib
cargo check --locked --target wasm32-unknown-unknown --no-default-features --features wasm
```

Set `TOCOLO_TEST_CACHE` to the complete cache for ignored tests. For the cross-backend comparison, save the FFI shared library produced by each Cargo command to a different path before the next build. Run the Python adapter from this checkout.

```sh
cargo build --locked --release --lib --no-default-features --features ffi,native-spm
cargo build --locked --release --lib --no-default-features --features ffi,portable-spm
PYTHONPATH=bindings/python python3 scripts/eval/verify_portable_spm.py \
  --native /path/to/reference-library --portable /path/to/portable-library \
  --cache /path/to/tokenizers --diagnostics /path/to/diagnostic-sources --atlas /path/to/atlas.parquet --stress
```

The parity harness uses Python SentencePiece, protobuf and the zstd CLI. The archive replay additionally uses PyArrow and the Atlas format wrapper. A new counter pool verifies a digest when loading each engine. Tests exercise failed and repaired loads, shared snapshots, UTF-8 batch errors, close during concurrent use, fitting bounds, unknown rates, exact decimal amounts, and disjoint chunk reconstruction.

The macOS arm64 wheel and native npm package were built and installed in clean consumers. The browser npm package was loaded in headless Chrome and its WebAssembly also ran under Node. The native and browser TypeScript declarations compiled together in strict mode. A compiled C consumer used the shipped header, closed a pool and counted a batch through the surviving handle. CI includes Linux, Windows, macOS, WebAssembly and a manylinux 2.28 wheel-repair job. Linux and Windows execution awaits a CI run. [Workflow](../.github/workflows/ci.yml)

### Notes on remaining distribution work

All planned v2 library capabilities—pure-Rust native `tokenizer.json` backends across all 160 pinned `tokenizer.json` artifacts, core-adaptive multi-GB/s intra-document parallelism, unified `src/request/` itemized breakdowns and `profile_request` section attribution, Anthropic multi-turn/tools/media, OpenAI Chat & Responses, Gemini `inlineData`, 120 verified single-user and open-weight chat templates, exact `token_spans`, incremental `StreamCounter`, overlapped/boundary-aware `chunk_with`, cost-capped `BatchPlanner`, multi-tier `PriceSheet`, custom tokenizer loading, compressed audio header probing (WAV/FLAC/OGG-Opus/MP3), video estimation, `.gitignore`-aware `count-dir`, air-gapped CLI cache bundling, and bindings for Python, Node/TS, C, C++17, Swift, Ruby, Go, and WebAssembly—are implemented (with Python, Node/TS, C, C++17, Swift, Ruby, and WebAssembly verified locally on macOS arm64; Go and Linux/Windows native packages configured in GitHub Actions CI). Publishing precompiled per-platform packages (PyPI wheels, platform-optional npm packages, crates.io, and npm WASM) and verifying Windows/Linux runners via GitHub Actions remain the primary release steps.

## 1.33.0

All 87 Rust checks passed on macOS arm64 with the tokenizer assets installed, including the documentation example. Rustfmt, Clippy and crate packaging passed. Clean installations of the Python wheel and Node tarball exercised all 80 audio input and 42 audio output profiles, the Canary locator and the inherited Grok estimate. Across 15 common clip durations, the WAV and sample-frame entry points agreed on 1,814 counts and 16 expected rejections. [Audio fixture results](evidence/multimodal-recordings.json)

All 152 identifiers in the original cohort were replayed on the same 137 raw strings using their provisioned profiles. The comparison table identifies the available hosted or checkpoint reference for each score. For Grok 4.20 Multi-Agent, xAI's documented deployment modes support inheriting a partial raw-text estimate. The direct hosted multi-agent score remains unavailable. [Shared comparison table](studies/cohort-accuracy.md) · [Evidence and limitations](studies/remaining-candidates.md#grok-420-deployment-modes)

Canary-Qwen matched the NeMo 2.5 length functions on 70 clip lengths. Whisper Large v2 matched its processor and convolution shapes on 12. Each matched its pinned text tokenizer on all 137 shared inputs. The StepAudio 3 Gen input and output estimates implement the published temporal rate. Separate Nova Pro and Grok 4.5 comparisons used 15 archived prompts and 105 pairwise changes per route. [Speech checks](studies/speech-and-frontier.md#canary-qwen-whisper-large-v2-and-stepaudio-3-gen) · [Nova and Grok results](evidence/session6-results.json)

## 1.32.0

On macOS arm64 all 86 Rust checks passed with the tokenizer cache installed, including the documentation example. Rustfmt and Clippy passed. Fresh installations of the Python wheel and npm tarball exercised Kimi text requests and image sizing.

All four Kimi checkpoints matched their published ordinary-text tokenizer and default chat renderer on 137 common inputs and their checkpoint-specific control and chunk-boundary suites. The generic text estimate matched 61/137. The independent hosted check matched 50/50 raw-text measurements each for K2.6, K2.7 Code and K3. The gateway profiles reproduced 9/9 Cloudflare request totals. On the mixed-provider K2.7 Code archive, the route estimate matched 35/43 and missed the other eight by one. [Profile selection and reproduction](studies/kimi-processors.md) · [Results](evidence/kimi-processor-results.json)

## 1.31.0

On macOS arm64 all 84 Rust checks passed with the complete tokenizer cache, including the documentation example. The Python wheel and npm tarball passed their native tests in fresh installations. Both bindings exercised 77 audio input and 41 audio output profiles. Rustfmt, Clippy and crate packaging passed. In one local release build, provisioning the Voxtral TTS counter from its cache and counting the first text took 79.4 ms. Reusing the Rust counter took 1.99 µs per 73-byte input and 1.87 ms per 74,752-byte input. [Benchmark code](../examples/throughput.rs)

The nine Mistral chat checkpoints matched the SDK on 1,141 distinct text inputs each. Voxtral TTS matched all 2,840 combinations of preset and input text and all 26 reference waveform lengths. The eight Mistral vision checkpoints matched all 15 image sizes. Five hosted routes matched all 50 common raw-text diagnostics each. A separate Large 4 hosted frame matched 42/42 archived inputs. [Public sources and reproduction](studies/mistral-processors.md) · [Per-checkpoint results](evidence/mistral-processor-results.json)

## 1.30.0

On macOS arm64 all 82 Rust checks passed with the complete tokenizer cache, including the documentation example. Rustfmt and Clippy passed. The wheel and npm tarball passed tests in fresh installs, including exact checkpoint counts and hosted estimates for DeepSeek and GLM. Their default templates matched the pinned Jinja implementation on 181 strings each and all tokenizer-defined added-token literals. [Template fixtures and source digests](evidence/user-message-results.json)

Eight additional recording sets check complete DeepSeek, GLM and GPT input counts on the common challenges. The Gemini replay verified 438 distinct metered response IDs across twelve routes. After collapsing retries, the recorded totals agreed on 36/36 distinct prompts. [Chat and Responses comparisons](studies/route-framing.md#deepseek-glm-and-gpt) · [Gemini resampling results](evidence/gemini-route-resample.json)

## 1.29.0

On macOS arm64, all 81 Rust checks passed with the full tokenizer cache, including the documentation example. Rustfmt, Clippy and crate packaging passed. Fresh installations of the Python wheel and Node package exercised 114 audio directions. The two Ming checkpoints matched their text references on 137 shared prompts each. The CPU reference codec produced the expected length in 14 encoder cases and 16 decoder cases. [Ming codec measurements](evidence/ming-audio-results.json) · [Text measurements](evidence/featured-text-results.json)

The Claude replay matched 392/392 independent inputs across four models and 48,809/48,809 published vocabulary probes. Five of 84 stream boundary cases still have errors. A separate replay matched every one of 25,000 Atlas inputs for each of Claude Opus 4.8, Gemini 2.5 Pro and Cohere Command A. GLM‑5.4, GPT‑6.2 Astra and GPT‑6.2 Sol each matched all 24 single-user Responses recordings. [Claude boundary cases](evidence/claude-vocabulary-results.json) · [Archive comparison by route](studies/route-framing.md#responses-endpoints)

## 1.28.0

On macOS arm64, 79 Rust checks passed with the complete tokenizer cache, including the documentation example. Formatting and Clippy passed. Python and Node tests passed in fresh installations of the native packages and exercised all 111 supported audio directions. Breeze and Fish S2 Pro each matched their published text tokenizer on 137 inputs. The Breeze acoustic replay exercised the encoder on 14 waveform lengths and the decoder on seven code lengths. [Audio measurements](evidence/breeze-audio-results.json) · [Text measurements](evidence/featured-text-results.json)

The archived-chat replay verified request bodies, streamed usage and route selection for seven measured profiles and four comparison models. The corpus includes 12 identical user-only prompts with usage on all 11 routes. The published results retain missing-usage counts and deduplicate retries. [Model-by-model errors](studies/route-framing.md)

## 1.27.0

The full-cache Rust suite passed 76 checks on macOS arm64, including the documentation example. Clean installations of the Python wheel and npm archive passed the binding suite across all 107 audio directions. Formatting and Clippy passed. Both Higgs identifiers select the same checkpoint. Their exact text results matched the 137 shared reference inputs and the audio estimate matched 16 decoder output shapes. Qwen Audio 3.1 ASR Flash matched both published audio-only WAV examples. The Grok study used separate prompt archives to test a candidate derived from 134 programming tasks. [Higgs evidence](studies/speech-and-frontier.md#boson-higgs-tts-3) · [Grok held-out results](studies/openrouter-task-study.md#grok-47-stream-boundaries)

The changed Python scripts pass Ruff. A repository-wide Ruff run also reports nine existing findings in four older verification scripts, covering imports, loop-variable bindings and conditional style.

## 1.26.0

All 74 Rust checks passed on macOS arm64 with the full cache, including the documentation test. Clippy and formatting passed. Clean installations of the wheel and npm archive passed the binding suite across all 104 supported audio directions. The Muse Voice Transcribe tests exercise complete chunks, partial chunks, the nine-chunk example and an unsupported output direction. The PCM and WAV suite records the quality of each count when a method mixes formula results and estimates. [Muse Voice Transcribe accounting](studies/speech-and-frontier.md#meta-muse-voice-transcribe) · [PCM and WAV results](evidence/multimodal-recordings.json)

## 1.25.0

The full-cache suite passed 73 Rust checks on macOS arm64, including the documentation test. Formatting and Clippy passed. Clean installations of the Python wheel and Node package passed their binding tests, including all 103 supported model/direction combinations. The four speech checkpoints were exercised on 65 common clip lengths and 137 common text inputs each. Offline replays reproduced the speech processor, Gemini SDK and Gemini embedding media reports. [Speech comparisons](studies/speech-and-frontier.md#cohere-transcribe-and-gemma-4) · [Embedding media](studies/speech-and-frontier.md#gemini-embedding-2) · [Gemini replies](studies/gemini4-and-qwen.md#long-mathematical-text-and-recorded-google-sdk-replies)

## 1.12.1

All 50 Rust checks passed on macOS arm64 with the full cache. Clippy and formatting passed. The installed Python and Node packages each matched the count, method and estimate label on all 87 application and edge prompts for Nova 2 Lite. Both passed the native binding tests. An offline replay of 196 archived Bedrock recordings across seven RubyLLM revisions reproduced the new evidence report byte for byte. Rebuilding the three common-prompt reports changed only the Nova 2 Lite model row and its associated method vector. The pinned historical Bedrock/Sonar baseline report also reproduced byte for byte. Linux and Windows execution are unverified for this patch. [Nova 2 Lite evidence and reproduction](studies/nova2-recordings.md)

## 1.12.0

All 50 Rust checks passed with the full tokenizer cache. Formatting and Clippy passed. The installed macOS arm64 wheel and npm package passed the binding suite. Each reproduced the expected count for all 37 supported model/direction combinations across 24 speech IDs and counted PCM WAV files. The Qwen processor report and the 17-model text report each reproduced byte for byte from cached public sources. The full-cache Rust suite covers WAV truncation, clip boundaries, incorrect sample rates, direction checks, numeric overflow, and checkpoint/Bedrock quality labels. The workflow includes Linux and Windows builds. This release was exercised locally on macOS arm64. [Speech and text results](studies/speech-and-frontier.md)

On this machine a prepared Python counter took **2.62 µs** to count a one-second GPT-Realtime 2.1 input clip supplied as frames and **2.65 µs** for an hour. These are medians of five 100,000-call runs through the installed binding, excluding file access. The Rust mixed-text benchmark for Amazon Ergo measured **385.7 ms** for setup and first count, **3.71 µs** for 73 bytes warm, and **32.55 MiB/s** for 74,752 bytes. Preparing the counter once amortizes the tokenizer load. [Text benchmark](../examples/throughput.rs)

## 1.11.0

All 44 Rust checks passed on macOS arm64 with the full cache. Formatting and Clippy passed. Both installed native packages passed the binding tests and reproduced the count, method and estimate quality for all 112 edge-case predictions for the two changed routes. The new evidence report reproduced byte for byte both from a fresh public download of the Sonar records and from its offline cache. Each model agreed with a separate Python invocation of its selected tokenizer on all 137 shared inputs. This comparison checks the installed candidate, while the Sonar receipts separately measure agreement with the service. Linux and Windows execution remains unverified for this release. [Comparisons and reproduction](studies/live-and-sonar.md)

## 1.10.0

All 44 Rust checks passed on macOS arm64 with the full tokenizer cache. Formatting and Clippy passed. The installed Python and Node packages each matched all 168 expected counts and method labels for the three changed Grok routes on 56 edge cases. Both passed the native binding tests. The Rust Grok profile and the independent Python implementation agreed on all 137 inputs for each of the three routes. The Grok and Nova/Sonar public evidence reports reproduced byte for byte offline. Linux and Windows execution remains unverified for this version. [Public data, results and reproduction](studies/grok-words-and-remaining-models.md)

The mixed-text Grok 4.3 benchmark measured 104.8 ms for preparation and first count with the asset on disk. With the prepared counter, 73 bytes took 4.57 µs and 74,752 bytes took 4.60 ms (15.49 MiB/s) in a single-threaded macOS arm64 release run. [Benchmark source](../examples/throughput.rs)

## 1.9.0

On macOS arm64 all 43 Rust checks passed with the full tokenizer cache, including the 152-model regression on the shared application and edge prompts. Formatting and Clippy passed. The installed Python wheel and Node package each reproduced all 896 edge-case predictions and method labels for the 16 updated models. Both passed the existing native binding tests. The Qwen and reasoning reports reproduced byte for byte from cached public sources. Linux and Windows execution remains unverified for this release. [Model-by-model evidence and reproduction commands](studies/specialist-validation.md) · [All 314 identifiers](models.md)

## 1.8.0

All 43 Rust checks passed on macOS arm64 with the full tokenizer cache. Rust formatting and Clippy passed. The installed Python wheel and Node tarball each matched all 336 edge-case predictions for the six updated IDs and passed their existing native binding tests. The Qwen evidence report reproduced from a fresh public download and from cache. The Gemini alias report reproduced from the pinned study checkout. Linux and Windows execution remains unverified for this version. [Qwen and Gemini evaluation](studies/qwen-character-and-gemini-aliases.md) · [Model inventory](models.md)

## 1.7.0

All 43 Rust checks passed on macOS arm64 in release mode with the full tokenizer cache, including the 152-ID regression on both shared local corpora. Rust formatting and Clippy passed. The installed Python wheel and Node tarball passed their native binding tests. The Mistral embedding and Nova evidence reports reproduced byte for byte using cached public data. Linux and Windows builds are configured in CI and remain unverified for this version. [Mistral embedding evidence](evidence/embedding-results.json) · [Nova measurements](evidence/nova-results.json) · [All model identifiers](models.md)

## 1.6.0

On macOS arm64, all 42 Rust checks passed in release mode with every provisioned tokenizer test enabled. Rust formatting and Clippy passed, including the new DashScope special-token and Unicode window checks. The installed Python and Node packages passed their native binding tests. The Gemini 4 report reproduced byte for byte from the offline source cache. All 3,700 SDK and checkpoint comparisons matched on the 50-string diagnostic suite. Linux and Windows execution remains pending external CI. [Gemini 4 and Qwen evidence](studies/gemini4-and-qwen.md) · [Source-specific scores by model](models.md)

On the Apple M5 Max, a single-threaded release run over the mixed-text sample below measured 2.25 µs per warm 73-byte call for Qwen Max and 7.50 µs for Gemini 4 Neon. For the repeated 74,752-byte sample the throughputs were 33.12 MiB/s and 6.27 MiB/s respectively. Preparation plus the first count took 34.2 ms and 28.6 ms with both tokenizer files on disk. [Benchmark source](../examples/throughput.rs)

## 1.5.0

On macOS arm64, all 41 Rust checks passed in release mode with the full cache and ignored integration tests enabled. Rust formatting and Clippy passed. The installed Python wheel and Node tarball passed their native binding tests. The 59-route diagnostic report and the embedding request report each reproduced byte for byte offline. The diagnostic report covers 2,938 usable recorded observations. Linux and Windows verification is configured in CI and remains unverified for this release. [Diagnostic validation](studies/diagnostic-validation.md) · [Inventory by model](models.md)

## 1.4.0

On macOS arm64, the 40 Rust checks passed again with the full tokenizer cache, including all original 152 IDs on the shared inputs. Rust formatting and Clippy passed. The installed Python and Node archives passed the binding smoke tests. The 13 hosted comparisons verified from their public records and again from the offline cache. The 12-route differential report reproduced byte for byte offline. [Hosted comparisons and limitations](studies/hosted-validation.md)

## 1.3.0

On macOS arm64, all 40 Rust checks passed in release mode with the full tokenizer cache and ignored integration tests enabled, including the two common-corpus reports. The macOS wheel and npm tarball passed their installed-package smoke tests. Both new archived-request reports reproduced byte for byte offline with the pinned source checkouts. [Public request measurements](studies/frontier-validation.md) · [Cross-model evaluation](studies/proxy-coverage.md)

## 1.0.0 verification

### Reference counts

The fixture contains 11 raw inputs, including English, Chinese, Japanese, Arabic, composed and decomposed accents, emoji, code, CRLF, literal special-token spellings, an embedded NUL and the empty string. It records counts from Python tiktoken 0.14.0 for the two bundled encodings and Python tokenizers 0.22.2 for 33 distinct external tokenizer files. The 67 pinned upstream repositories share some byte-identical files. The Rust release suite matched all 385 reference counts. HF comparisons exercise a second language binding to the same tokenizer implementation. They check artifact selection and library configuration. [Reference fixture](../tests/fixtures/vectors.json) · [Generator](../scripts/eval/reference_vectors.py)

Other tests exercise CLI stdin and error exits, strict mode, corrupt assets, long sequences that exceed typical embedding caps, native image headers, provider sizing examples, PDF files, calibration and native handle lifetimes. The default suite requires no model downloads. To run all parity tests, provision the pinned files into one cache directory and run the following commands from the checkout.

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --offline
TOCOLO_TEST_CACHE=/path/to/cache cargo test --release --locked -- --include-ignored
```

Use `scripts/fetch_tokenizer.py MODEL --cache DIR` for public artifacts and its local-file option for authorized gated files. To regenerate the fixture, install the pinned Python reference versions and run `python scripts/eval/reference_vectors.py /path/to/cache`. Python tiktoken can acquire its reference vocabularies on first use.

### Proxy error

The proxy is a real alternate tokenizer. Its count can differ materially on the same bytes. On the small fixture above, withholding each pinned tokenizer gave these weighted absolute percentage errors. This comparison illustrates error on edge cases. It supplies no error bound for production prompts or closed providers.

| Target tokenizer | Sum of absolute token differences / target tokens | WAPE |
| --- | ---: | ---: |
| Qwen3-8B | 20 / 63 | 31.7% |
| MiniMax-M2.7 | 11 / 60 | 18.3% |
| DeepSeek-V4-Pro | 8 / 69 | 11.6% |
| Llama-3.1-8B-Instruct | 6 / 75 | 8.0% |

Provider-side Claude and GPT-6 usage has not been independently validated for this release. For closed models, the optional calibration tool reports both unadjusted and calibrated errors on a separate workload holdout. [Calibration contract](architecture.md#workload-calibration)

### Performance

One release-mode run on an Apple M5 Max with Rust 1.100.1. The example measures a single thread calling the Rust library directly on a repeated mixed English, Chinese and code sample. The cold column includes model preparation and the first count. Each warm measurement reuses the counter. Disk caching, hardware, prompt shape, tokenizer and concurrency affect the numbers.

| Model | Prepare + first count | 73-byte warm call | 74,752-byte warm call | Large-input throughput |
| --- | ---: | ---: | ---: | ---: |
| GPT-4o, bundled o200k_base | 63.6 ms | 2.20 µs | 1.76 ms | 40.4 MiB/s |
| Qwen3-8B, verified tokenizer.json | 132.4 ms | 16.01 µs | 13.37 ms | 5.33 MiB/s |

```sh
cargo run --release --locked --example throughput
cargo run --release --locked --example throughput -- Qwen/Qwen3-8B /path/to/cache
```

### Packaging and platforms

The wheel and npm tarball were built and installed into clean consumers on macOS arm64. The Python test used 3.13 and the Node test used 22. A TypeScript consumer was type-checked against the packaged declaration file. Host-native builds and smoke tests for Linux, macOS and Windows are defined in the GitHub workflow. Linux and Windows execution is pending external CI. The Linux build emits a host-platform wheel without a manylinux portability certification. [CI workflow](../.github/workflows/ci.yml)

The Rust dependency audit on December 5, 2026 reported zero known vulnerabilities and one maintenance warning for the transitive paste procedural macro used by tokenizers. The npm production dependency audit reported zero known vulnerabilities. Repeat both checks when preparing a later release.
