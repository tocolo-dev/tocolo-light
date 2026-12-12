# Verification issues and improvements

## Resolved during integration

### V-001 · The original gem failed to load on a clean Ruby 4 installation

**Impact.** The original gem declared Ruby 3.1 or newer. On macOS ARM64 with Ruby 4.0.1 the gem built and installed successfully. Requiring it raised `LoadError: cannot load such file -- fiddle` at line 3 of the installed binding. The exception reaches consumers before they can open a counter. Ruby 4 moved Fiddle out of the default gem set. The current gemspec has no runtime dependency on it. [Ruby binding](../bindings/ruby/lib/tocolo.rb) · [Gemspec](../bindings/ruby/tocolo.gemspec)

**Reproduce.** Build the gem, install it into a new gem directory under Ruby 4, set both `GEM_HOME` and `GEM_PATH` to that directory, and run `ruby -e 'require "tocolo"'`. The local package lane uses this isolation and the native library from the candidate wheel. A passing run with an explicitly supplied Fiddle package is a diagnostic control. The release gate uses the clean install.

**Control.** Supplying the separately installed, digest-verified Fiddle 1.1.8 gem let the same Ruby 4 consumer pass all 14 shared cases.

**Resolution.** The gem now declares Fiddle as a runtime dependency. The offline install test makes the pinned gem available to RubyGems and requires the resolver to install it automatically. The clean Ruby 4.0.1 import passed.

### V-003 · Budget checks rejected fitting Unicode and special tokens

The optimized Hugging Face byte-level BPE path checked normalization on individual pieces. For Qwen3 the decomposed string `e\u0301` counts as one token yet failed a one-token budget. The hint now checks the complete visited prefix and falls back at uncertain normalization boundaries. DashScope now recognizes registered markers within each encoder window, so `<|endoftext|>` survives a one-token truncation on `qwen-max`.

The first expanded probe on `ea4ae23` found 7,745 false rejections in 137,502 comparisons across 106 representative routes. This stress corpus overrepresents decomposed text. The same comparisons passed with the fixes. [Rust regressions](../tests/budget.rs) and [consistency checks](../scripts/verification/oracles.py) preserve the witnesses.

### V-004 · SentencePiece could panic when escaping three or more spaces

The accelerated space replacement loop added relative offsets to a moving cursor. It now uses a fixed base. A cache-free [regression test](../src/backends/metaspace.rs) checks repeated spaces and multibyte text. The cached comparison against SentencePiece also covers this path.

### V-005 · Cache cleanup could delete unrelated data

The CLI, Python and Node helpers treated arbitrary filenames as obsolete cache entries and recursively removed directories at pinned digest paths. Cleanup now recognizes lowercase SHA-256 names and stale staging files. Only empty pinned directories are eligible. [CLI tests](../tests/cli.rs), [Python tests](../tests/native_python.py) and [Node tests](../tests/native_node.mjs) exercise preview and execution. Use a dedicated cache directory because unrelated files can still look like digests.

### V-006 · Sampling could return zero for long tokens

A 64-byte window inside a long run of spaces could contain no token starts. On 262,144 spaces the GPT-4o estimate moved from zero to the full count of 2,048. The sampler credits fractional overlap and includes extra context for repeated bytes. Claude sampling now handles trailing padding according to the frame rules. [Budget regressions](../tests/budget.rs) cover memory and files. A heterogeneous document can still have dense regions outside sampled windows.

### V-007 · MP3 duration and PDF spacing depended on representation

A synthetic 704-frame MP3 with a low-bitrate introduction produced 225 tokens from a buffer and 1,552 from disk. Both now match the frame-based expectation of 169. The [MP3 test](../tests/audio.rs) covers a small complete clip and a longer clip with bounded reads. Long variable-bitrate files without duration metadata remain estimates. The [PDF test](../tests/media.rs) checks equivalent integer and decimal text spacing.

### V-008 · Request structure and binding conversions could change counts

[Request tests](../tests/requests.rs) now preserve Gemini tool-result media and parallel function calls during trimming. [Pricing tests](../tests/pricing.rs) exercise overrides via aliases and dated snapshots. Native binding tests cover shared or subclassed byte views, reentrant argument conversions and large integer billing fields.

### V-009 · Setup alone appeared to pass the release gate

A setup-only run could display a release success heading. The [report tests](../scripts/verification/test_report.py) exercise partial runs, stale source, missing coverage and nested failures. The [playground check](../tests/playground.mjs) runs in Chromium against the same full WASM archive used by the package consumers.

### V-010 · Rust dependency advisories

The December 11 dependency audit flagged `serde_json` 1.0.154 in both lockfiles. The minimum and locks now use 1.0.157, covering [RUSTSEC-2026-0649](https://rustsec.org/advisories/RUSTSEC-2026-0649.html), [RUSTSEC-2026-0650](https://rustsec.org/advisories/RUSTSEC-2026-0650.html) and [RUSTSEC-2026-0659](https://rustsec.org/advisories/RUSTSEC-2026-0659.html). Recheck with `cargo audit` and `cargo audit -f verification/kani/Cargo.lock`. The optional HF dependency graph still includes the unmaintained `paste` macro crate. Track its removal upstream when updating `tokenizers`.

### V-011 · A fresh Cargo resolution changed exact Qwen counts

With Unicode 18 normalization, `e\u{05c8}\u{0301}` changed from four tokens to three. The pinned Hugging Face reference yields IDs `[68, 147, 230, 53839]`. Of 2,448 probes selected for Unicode changes, 514 Qwen counts changed. This intentionally biased diagnostic set cannot measure production prevalence. The manifest now pins normalization, category and segmentation data. A [standalone consumer](../verification/bindings/consumer.rs) and the locked test both exercise the witness. Check dependency resolution with applications requiring newer Unicode crates. An exact pin can conflict with another compatible-version requirement.

### V-012 · Sparse embedding samples missed all tokens

A 27-input stress corpus over seven routes and three window widths contained 18 BGE-M3 samples that returned zero when the full count was one to five. A local fallback for zero estimates up to 1 MiB corrected all 18 in the replay. For larger inputs keep the estimate provisional. [Regression test](../tests/budget.rs)

### V-013 · Variable bitrate intros and outros skewed MP3 duration

For 1,024 frames at 32 kbps and 1,024 at 320 kbps, both at 48 kHz, the previous heuristic gave 418 tokens or 1,433 with the order reversed. Both now agree with the 492-token duration calculation. Across 70 synthetic two-rate clips in both orders, mean absolute relative error dropped from 83.7% to 3.0%. Five cases became worse and the worst remaining error was 10.9%. This is a stress test. For long unindexed clips the read limit remains 128 KiB, with up to 32 additional seeks. See V-016 for the follow-up on shorter clips. [Audio tests](../tests/audio.rs)

### V-002 · Haiku 4.5 assistant-prefill framing

**Scope.** On the newly introduced six-request public holdout, five complete requests matched their recorded Messages input usage. The Haiku 4.5 assistant-prefill request with a stop sequence overcounted by three. Tocolo correctly marks this operation as an estimate. The unchanged baseline preserves this original discrepancy. [Pinned public cassette](https://github.com/simonw/llm-anthropic/blob/30d4d939c4b48b45115c2c1a95332d1d0688277c/tests/cassettes/test_anthropic/test_prompt_with_prefill_and_stop_sequences.yaml)

**Reproduce.** Run the `closed` lane with the prepared public references and inspect `source_holdout.records`. The row includes the complete request fingerprint, response ID and signed difference.

**Resolution.** [Anthropic's migration guide](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide) describes the final assistant text as a continuation on Haiku 4.5 with thinking off. The existing base frame already opens the reply. Tocolo now charges the text without an additional turn header when a user turn is followed by a final plain assistant prefill. Both request paths agree. The six original requests now match, and remain labeled estimates. Treat these cassettes as regressions and obtain an untouched source for new generalization claims.

### V-015 · Medium documents queued behind a small thread pool

Lowering the parallel threshold from 128 KiB to 64 KiB improved isolated counts but queued independent callers on a deliberately restricted two-worker pool. Eight concurrent callers took more than twice as long per request in a stress run. The affected backends now try to reserve capacity for two workers per medium document. Excess callers immediately count serially. This is a process-wide scheduling hint and separate Rayon pools can compete for it. It cannot change token boundaries. The paired benchmark includes four concurrent clients. Continue to measure deployment-specific thread limits.

### V-016 · Short unindexed MP3s missed audible duration changes

On two speech and two music recordings converted to five encodings, the old probe returned 170 instead of 168 tokens, 600 instead of 615, and 250 instead of 251 for three unindexed MP3s. Walking consecutive frames up to 1 MiB corrected all three. All 20 variants matched the decoded PCM duration at 10 tokens/s on macOS ARM64. Disk and memory agreed. The indexed fast path still uses the advertised number of frames. Longer recordings, gapless padding and variable sample rates need a broader corpus. [Replay instructions](README.md#optional-calibration)

### V-017 · Periodic windows concealed shared rounding errors

On 262,144 repeated ASCII zeros a 64-byte window can miss the same fractional token at every draw. For Claude Opus 5.5 the old interval missed the full count by more than a thousand tokens. The sampler accounts for one token per average window on engines that subtract prefix counts. Across 567 synthetic comparisons on seven models, 27 fell back to full counting. Among the other 540, empirical coverage improved from 451 to 476 while mean relative half-width grew from 1.35% to 1.86%. The point estimates stayed unchanged. A separate trial drawing offsets anywhere in the stratum worsened the 95th percentile relative error, so the existing block selection remains. [Reproduce](README.md#optional-calibration)

### V-023 · A guessed snapshot advertised exact capabilities

On `32c6ad1`, `tocolo info gpt-4o-2099-01-01` reported an exact tokenizer even though the raw count was an estimate and strict mode rejected it. ID-aware metadata now keeps the fallback flag. The canonical model retains its own capabilities. [Regression tests](../tests/alias_capabilities.rs) cover bundled and installed engines.

### V-024 · GLM tiny images and odd Voyage video frame counts

GLM first upscales the shorter edge to 28 pixels. Voyage 3.5 uses whole frame pairs. A 1,999 ms clip at two FPS and 1,000 × 501 pixels now uses 894 tokens, previously 1,341. [Processor comparisons](README.md) check dimensions, frame boundaries and error paths. These observations describe the public processors.

### V-025 · Local release tag and ABI disagreed

The local `v2.0.0` tag points to `2bc8391` with `lexcount_v1_open`. The manifests at `c4973d3` still used that version with a new ABI. The candidate now uses 2.1.0 across packages. A [release check](../scripts/verification/release_identity.py) rejects inconsistencies and collisions with a known root or Go tag. No existing tag moved. Public registry ownership, remote tag history, and the Go module host still need confirmation at publication time.

### V-026 · Python type imports worked only in the checker

For the former wheel, mypy accepted `from tocolo import Count` but the import failed in Python. Public types now share runtime definitions with the stub. The cache CLI no longer infers a single result shape for all commands. CI executes and type-checks an [installed consumer](bindings/python-types.py) and compares the stub with runtime definitions.

### V-028 · Copying a Python handle separated its close state from its native pointer

A shallow copy retained a non-null pointer after the owner closed. The Python wrapper rejects copies, serialization and reinitialization of live handles. A reusable context manager holds the handle until all readers exit. The [installed wheel tests](../tests/native_python.py) check counter, stream and pool ownership without dereferencing any freed pointer.

### V-029 · Multiple release versions blocked local verification

With 2.0.0 and 2.1.0 in the same distribution directory, unpacking a single glob result failed before consumer tests ran. Browser and package checks now [select the manifest version](../scripts/verification/release_identity.py) and fail with the filenames if a native build is ambiguous. A regression test includes earlier, prerelease and similarly named versions.

### V-030 · Locally linked macOS clients depended on Cargo intermediates

The default install name pointed inside Cargo's build directory. A C executable stopped loading the retained library after cleaning build files. Use `python3 scripts/package_native.py --only library` to stage a separate copy in `dist/native`. On macOS it uses `@rpath/libtocolo.dylib`. CI checks the install name and runs a relocated client. Keeping this step outside Cargo avoids changing downstream extension names. A client linked with `-Wl,-rpath,@loader_path` ran beside a relocated copy without a library path override.

### V-031 · Counter closed while Python was installing a text reader

Closing a counter between profile validation and accelerator initialization could leave a live reader on a closed handle. Install both under one lifetime lease. A [regression test](../tests/native_python.py) pauses initialization and checks concurrent close. The [installed wheel tests](../tests/accelerated_python.py) also exercise reentrant iterators, simultaneous readers and the ordinary ctypes path.

### V-022 · Publication evidence for source and WebAssembly archives

The [release workflow](../.github/workflows/release.yml) passes the tested crate and both WASM digests to publication. The [archive check](../scripts/verification/release_archives.py) rejects missing or replaced files, a mismatched rebuild and a different Cargo publish checksum. These checks protect against an artifact swap under a trusted build job. They do not sign the build or certify registry ownership.

### V-032 · Copying native handles could separate ownership from use

Copying a Go value used to duplicate its close state. Go handles now share ownership across copies. A Ruby `dup` or `clone` of a native handle raises `TypeError`. See the [Go tests](../bindings/go/tocolo_test.go) and [Ruby tests](../tests/native_ruby.rb).

### V-033 · A clean Node install could disagree with the development tree

The previous lockfile omitted platform packages. The new lockfile includes optional platform dependencies. Reproduce the consumer smoke test from `npm ci --ignore-scripts` in the Node binding directory and install the built archive in a separate directory.

### V-034 · A former document edge can change a recount by one token

A test build that let Claude reuse an old terminal region inside the document returned 5,598 tokens for a fresh count of 5,599. Recount preserves both document edges, verifies both joins on each edit and falls back to ordinary counting when needed. See the [regression cases](../tests/budget.rs) and [snapshot tests](../src/recount.rs).

### V-035 · C output slots could be uninitialized

A caller can pass writable storage without an existing Rust value. Taking a mutable reference to a typed result before writing the first value assumed initialization. The ABI now uses uninitialized storage for these outputs. Regression coverage includes scalar, array and pointer outputs. The caller still owns buffer lengths, non-aliasing and handle lifetimes.

### V-036 · Python counter construction could overlap cleanup

Repeated initialization and reentrant callbacks could disrupt ownership. The wrapper now coordinates initialization with the same lifetime machinery as operations and close. Native Python tests exercise repeated initialization, reentrancy and integer conversion on both transport paths.

### V-037 · File operations could open a special file before checking its type

Tokenizer, media and sampled file inputs now check for regular files before open and recheck the handle. Unix opens also request nonblocking mode. Explicit symlinks to regular files remain usable. The cache and directory walker retain stricter final-component checks. See [integration boundaries](../SECURITY.md#integrating-tocolo).

### V-038 · The native-only SentencePiece configuration stopped compiling

Enabling all features selected the portable implementation and hid a stale reference adapter. The optional native implementation now declines unsupported optimization hints. CI compiles it with default features disabled. The [cross-backend procedure](../docs/verification.md) compares complete counts.

### V-039 · Pool eviction missed a loaded fallback vocabulary

When the primary Gemini artifact was absent, a prior compatible vocabulary could populate a different slot. Evicting the requested model left that engine loaded. The pool now records a fallback only after a successful load and verifies the slot under the registry lock. Tests check eviction, independent direct loads, replacement and survival of existing counters.

### V-040 · Runtime operations could be missing from TypeScript

The JSON `currency_cost` operation worked at runtime but lacked a TypeScript overload. The packaged consumer now compiles successful operation fixtures against the public declaration file. Typed checks also cover nullable price sheets and decimal-string results.

### V-041 · Node cache downloads could leave a response open

Rejected redirects and file creation errors now release their response bodies. Offline tests cover both paths and verify that a redirect to another host drops authorization.

## Open product issues

### V-014 · Nova v1 estimates still undercount some multilingual inputs

On 50 public diagnostic strings for Nova Pro, keeping ASCII digit splitting and using the installed Mistral Large 3 tokenizer reduced mean absolute error from 4.06 to 3.44 and maximum undercount from 25 to 8. Exact matches fell from 9 to 6. The three longer request comparisons are encouraging, but request overhead is unknown. The deployed route keeps its bundled tokenizer. Add independent Bedrock text pairs and streamed output boundaries before introducing a new artifact requirement. Reproduce with the [Nova evaluator](../scripts/eval/score_nova.py) and the diagnostic cache from `prepare`.

```sh
TOCOLO_LIBRARY="$LIB" python3 scripts/eval/score_nova.py --fetch \
  --diagnostics target/verification/references/hosted --study target/nova-study \
  --compare mistralai/Mistral-Large-3-675B-Instruct-2512 --compare Amazon-FMR/Ergo \
  --output target/nova-comparison.json
```

### V-018 · Sampled intervals still miss some periodic and localized changes

The V-017 stress corpus is deliberately adversarial and the intervals covered 88.1% of non-fallback cases. Do not use them for guaranteed admission. Keep the existing full-count escalation for strict context checks. Evaluate stratified window phase, coverage and width together on independent, naturally occurring text before changing stopping rules or advertising a coverage rate.

### V-019 · Nova replies include unexplained tokens

The [usage replay](../scripts/verification/holdout.py) matched all four short Bedrock single-user inputs. The four completed Nova replies undercounted by 2, 2, 3 and 5 tokens. Two Grok 4.3 gateway replies matched after separating reasoning. These narrow observations cannot distinguish end markers from tokenizer differences. Seek independently recorded multilingual requests and replies with explicit token boundaries before changing the estimator. Never infer a fixed correction from these records.

### V-020 · AWS publishes inconsistent Nova 2 Lite counts above 16 minutes

The [AWS guide](https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.html) describes 960 sampled frames for long videos but gives 1,200 frames for 20 minutes. Tocolo rejects longer Nova 2 Lite clips until the policy is verified. A direct 20-minute public example that separates video from other input would distinguish 276,480 from 345,600 tokens.

### V-021 · Hosted preprocessing can differ from a public processor

**Reproduce** with a 2,048 × 2,048 image on `Qwen/Qwen3-VL-Embedding-2B`. The default [processor](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda/preprocessor_config.json) caps area at 1,310,720 pixels. The [optional helper](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda/scripts/qwen3_vl_embedding.py) overrides it to 1,843,200. These yield different spatial grids. Tocolo implements the former. Video timestamp labels, optional soundtrack extraction and custom query templates can introduce further differences.

**Next check** is an independent set of public, versioned processor fixtures covering both presets, including image downscaling and sampled clip boundaries. Keep the request quality at estimate until the wrapper is known. [Coverage conventions](../docs/multimodal.md)

### V-027 · Regenerating against the latest metadata can remove supported operations

A control run from the December 11 snapshot changed 25 unrelated existing IDs and three pricing entries. The Korean additions were compared with a control using the same upstream file, then applied without rewriting the older entries. See [model gaps and regeneration evidence](../docs/studies/model-gaps.md). Keep the metadata review gate. Before the next full refresh, move verified provider overrides into stable generator inputs and reconcile each price change with its original source.

## Improvements to consider

- **Expand typed calls beyond operation parity.** The current matrix exercises every JSON operation. More direct wrapper tests should target optional arguments, large integer costs and concurrent disposal.
- **Review Korean framing separately.** The [Korean study](../docs/studies/korean-tokenizers.md) covers 20 checkpoints with 19 catalog IDs. A.X default user turns and explicit KURE-v3 query and passage prefixes have replay fixtures. Verify KURE-v2 query expansion, further chat templates and model-specific media separately.
- **Stage further dependency upgrades.** The compatible Cargo update on December 11 left `base64`, `imagesize` and `fancy-regex` outside the current ranges. Test these separately against malformed encodings, media dimensions and scanner parity. Keep the independently pinned Python Tokenizers oracle until a separate reference refresh is reviewed.
- **Measure tail latency.** Compare parallel and serial throughput under sustained contention and separate application-owned thread pools. Short prompts and statistical sampling need separate baselines. Keep changes to the shared scanner conditional on exact parity across thread counts.

- **Generate coverage claims from the executed inventory.** Already-present corpus regression tests can stop at the first unprovisioned tokenizer. Publish missing, failed, independently verified, and local-replay-only outcomes separately. Distinguish CI job success from actual coverage of a named capability.
- **Preserve source differences for reconstructed estimators.** DashScope ranked text, the Gemini 4 reconstruction and Grok's ASCII word method have distinct processing on top of their pinned bytes. Strengthen agreement evidence at the exposed operation and model revision. Continue to label the local fingerprint as such.
- **Use dated, grouped evidence for provider accuracy.** The 50 diagnostic prompts are shared across many routes. Record their deduplicated text count and provider-observed errors alongside route/fixture executions. The observed maximum undercount can matter more to budgeting callers than a mean.
- **Make evidence expiration explicit for hosted estimates.** The latest public SDK and processor can be checked cheaply. A dated provider recording answers a different question. Record a new evidence date and cohort when a current model alias moves, keeping the previous release's measurements available for comparison.
- **Keep measurement units in binding contracts.** The catalog now distinguishes audio tokens, encoder positions, codec frames and placeholders. Exercise units wherever applications use a count for admission or cost. The inventory compares advertised audio units with actual results for every supported direction.
- **Verify platform-specific install results.** The release workflow now checks eight matching receipts. Before publishing, inspect the first dry run on native Windows, macOS and Linux runners, including the repaired manylinux wheel.
- **Track the cost of verification itself.** The first two full local runs spent roughly six minutes apiece in the Rust matrix. Use the monthly history to identify duplication before adding another mandatory lane. Record human maintenance time separately from machine time.
