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

With Unicode 18 normalization, `e\u{05c8}\u{0301}` changed from four tokens to three. The pinned Hugging Face reference yields IDs `[68, 147, 230, 53839]`. Of 2,448 probes selected for Unicode changes, 514 Qwen counts changed. This intentionally biased diagnostic set cannot measure production prevalence. Hugging Face tokenizers use the corresponding alignment and BERT tables. The release lockfile records the tested versions. See V-089 for downstream resolution.

### V-012 · Sparse embedding samples missed all tokens

A 27-input stress corpus over seven routes and three window widths contained 18 BGE-M3 samples that returned zero when the full count was one to five. A local fallback for zero estimates up to 1 MiB corrected all 18 in the replay. For larger inputs keep the estimate provisional. [Regression test](../tests/budget.rs)

### V-013 · Variable bitrate intros and outros skewed MP3 duration

For 1,024 frames at 32 kbps and 1,024 at 320 kbps, both at 48 kHz, the previous heuristic gave 418 tokens or 1,433 with the order reversed. Both now agree with the 492-token duration calculation. Across 70 synthetic two-rate clips in both orders, mean absolute relative error dropped from 83.7% to 3.0%. Five cases became worse and the worst remaining error was 10.9%. This is a stress test. For long unindexed clips the read limit remains 128 KiB, with up to 32 additional seeks. See V-016 for the follow-up on shorter clips. [Audio tests](../tests/audio.rs)

### V-002 · Haiku 4.5 assistant-prefill framing

**Scope.** On the newly introduced six-request public holdout, five complete requests matched their recorded Messages input usage. The Haiku 4.5 assistant-prefill request with a stop sequence overcounted by three. Tocolo correctly marks this operation as an estimate. The unchanged baseline preserves this original discrepancy. [Pinned public cassette](https://github.com/simonw/llm-anthropic/blob/30d4d939c4b48b45115c2c1a95332d1d0688277c/tests/cassettes/test_anthropic/test_prompt_with_prefill_and_stop_sequences.yaml)

**Reproduce.** Run the `closed` lane with the prepared public references and inspect `source_holdout.records`. The row includes the complete request fingerprint, response ID and signed difference.

**Resolution.** [Anthropic's migration guide](https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide) describes the final assistant text as a continuation on Haiku 4.5 with thinking off. The existing base frame already opens the reply. Tocolo now charges the text without an additional turn header when a user turn is followed by a final plain assistant prefill. Both request paths agree. The six original requests now match, and remain labeled estimates. Treat these cassettes as regressions and obtain an untouched source for new generalization claims.

### V-015 · Medium documents queued behind a small thread pool

Lowering the parallel threshold from 128 KiB to 64 KiB improved isolated counts but queued independent callers on a deliberately restricted two-worker pool. Eight concurrent callers took more than twice as long per request in a stress run. The same effect appeared on larger inputs, including single-line Metaspace and SentencePiece documents. Each participating backend now tries to reserve capacity for two workers per split document, starting at 64 KiB. Excess callers immediately count serially. This is a process-wide scheduling hint and separate Rayon pools can compete for it. It cannot change token boundaries. The paired benchmark includes four concurrent clients. Continue to measure deployment-specific thread limits.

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

### V-042 · BERT normalization and greedy matching disagreed with the reference

Differences in accent classification, punctuation and format characters changed token counts. In particular, U+061D inside an unknown word and U+1734 after a letter follow the Unicode categories used by the reference normalizer. The [native WordPiece tests](../src/backends/wordpiece.rs) now check the optimized lookups over all Unicode scalar values, incomplete words, long runs and added-token boundaries. An unknown suffix invalidates the whole word.

### V-043 · Cache bundles and ignored directories could produce partial or misleading results

Bundle export checks the digest during the copy, protects active cache entries and replaces a previous bundle only on success. Import verifies the bundle and preflights every destination. Each file is committed independently, so a later I/O failure can still leave a partially installed set. [CLI cache tests](../src/cache_cli.rs) cover preserved outputs, invalid destinations and unreadable caches. [Directory tests](../src/dir_cli.rs) cover later ignore-file precedence and malformed prices.

### V-044 · A hosted tool could be charged as a client-defined function

The [Messages adapter](../src/request/anthropic.rs) rejects server-managed tools and MCP connections whose hidden definitions cannot be counted locally. It discards connection details while checking for the presence of servers. [Request tests](../tests/requests.rs) and [CLI tests](../tests/cli.rs) cover direct and automatic routing.

### V-045 · Two image estimates used incorrect grids

A 480 × 480 image on Gemma 4 needs 258 positions with the tested defaults, up from 102. For Llama 4 a 336 × 336 image needs 147 positions, down from 288. [Independent processor captures](../tests/fixtures/contracts/image-processors.json) cover resizing, tile selection, delimiters and very thin images. See the [processor notes](../docs/multimodal.md) for hosted limitations.

### V-046 · Pricing could drop units or miss the long-context rate

At 272,001 billable input audio tokens some Astra aliases used half the canonical rate. A separate JSONL fallback priced 600 audio context positions as 600 billable units instead of 1,200 when only text rates were available. [Pricing tests](../tests/pricing.rs) and [batch tests](../tests/cli.rs) cover both. Projections share the same calculation and use dedicated rates whenever available. Batch totals reject overflow and the Rust cost types reject malformed integer totals during deserialization.

### V-047 · Rounded UTF-8 windows could exceed the byte allowance

A sample of multi-byte characters read 532 bytes with a 528-byte allowance. The [sampler](../src/estimate.rs) now limits each new draw by the remaining budget after deduplicating overlap. The [budget suite](../tests/budget.rs) includes the witness. The empirical interval limitation in V-018 still applies.

### V-048 · A streaming counter could repeatedly recount a finished paragraph

An old newline could take precedence over a much later safe split. The scanner now takes the rightmost usable boundary and keeps registered runs of spaces intact. [Streaming tests](../src/stream.rs) compare partial updates to full counts and verify rollback on invalid UTF-8. Unbroken inputs and engines without safe splits may still retain the full tail.

### V-049 · Default embedding markers could truncate an admitted input

Qwen3 text embedding processors append one end marker. The three text checkpoints now reserve one of 32,768 positions. The Qwen3-VL embedding helper truncates at 8,192 processed positions. The two raw budgets leave 20 positions for its default prompt. A [processor replay](../tests/fixtures/qwen_vl_embedding.json) checks the framing, including whitespace joins and image markers. Structured budget checks compare the processed total directly with 8,192. The [independent oracle](../scripts/verification/oracles.py) checks raw limits plus automatic markers on pinned embedding checkpoints. The browser also displays the smaller of the input and combined limits. For GPT-5, 272,001 input tokens already exceed its input cap.

### V-050 · Packaging and loader defaults could depend on the build machine

Packagers remap local checkout and home paths in new Rust builds. They preserve externally supplied binaries. The [installed Ruby gem](../bindings/ruby/README.md) requires a trusted library path and the checkout can use its own release build. The Rust archive includes all integration test sources and their small compile-time fixtures. Package consumers check their own installed documentation and notices.

### V-052 · Gemma 4 conversation history could retain stale reasoning

The pinned templates discard separate reasoning before the last user turn and hide inline thought channels in assistant text. They also trim content per part and continue a single turn across consecutive assistant messages. The [history regressions](../tests/user_message.rs) cover these rules and the extra space after an array-valued system message. A canonical request with one system text part uses scalar framing.

### V-053 · Request detection could lose fields or grant an unearned cache discount

The CLI now preserves provider-specific request shapes and warnings in [profile and batch mode](../tests/cli.rs). An invalid native Messages payload fails validation. A cache breakpoint marks reusable content. It does not prove a cache hit. The default quote charges the full input unless the caller supplies measured usage.

### V-054 · Claude tool and schema estimates missed provider instructions

The [Messages adapter](../src/request/anthropic.rs) accounts for the documented tool prompt once, including forced tool choice where specified. It reads legacy and current structured output formats, estimates instructions for wrapped JSON schemas and warns when an adjustment is unavailable. The [replayed requests](../docs/live-verification.md#examples-from-real-recordings) still show undercounts. See V-051 before using a tool estimate for admission.

### V-055 · A custom tokenizer could discard all of a nonempty input

A Hugging Face splitter configured to remove delimiters can leave zero tokens. A byte-level vocabulary can also omit control bytes. [Tokenizer tests](../src/backends/hf_bpe.rs) and [budget tests](../tests/budget.rs) check these paths against full counts, including zero-token limits and custom tiktoken regexes that skip unmatched bytes. Only byte-covering pretokenizers may use maximum token width to prove overflow.

### V-056 · A default template could be labeled exact after a caller changed it

Chat and Responses now flag explicit template controls and reasoning settings. The [scalar checkpoint cases](../tests/user_message.rs) keep Granite and MiniCPM5 text lists separate from raw strings. Use the original adapter to retain these warnings. [Reference setup and scope](../docs/studies/user-messages.md#checkpoint-specific-verification)

### V-057 · Structured embedding totals omitted automatic markers

The [embedding adapter](../src/request/embedding.rs) now includes the pinned single-sequence markers and restores those positions to the processed budget. Raw limits are unchanged. [Independent replay](../docs/live-verification.md#examples-from-real-recordings) matched 20 of 22 routed observations after this change. The two remaining differences need more evidence.

### V-058 · Long Cohere inputs could acquire extra token boundaries

The isolated digit pattern hit the regular expression backtracking limit even in long stretches without digits. The [BPE splitter](../src/backends/hf_bpe.rs) now groups decimal runs from the right and checks the final word boundary explicitly. Regression cases cover long gaps and mixed scripts. Checkpoints with this stage include Command A+, Embed v5 Pro and Tiny Aya.

### V-059 · Partial tokenizer caches could hide missing verification assets

Four reranker recipes relied on files that were available during a full replay but absent in the pull request lane. The reduced cache now includes their representative pins. The [prompt coverage test](../tests/user_message.rs) checks each ID against a reference case and catches substitutions that leave the catalog size unchanged.

### V-060 · Planning could fail on a missing optional tokenizer

The [hosted planner](../scripts/validate_live.py) reports unavailable local tokenizers as exclusions when automatically selecting models. Explicit model requests and damaged assets still fail. It reuses a bounded pool across aliases of the same file, preserving the original order for budget decisions.

### V-061 · Counters could ignore a tariff for the requested ID

A sheet with a base rate of 11 and a dated rate of 19 returned 19 through the CLI and 11 through a counter. Counters now preserve the requested ID for pricing while sharing tokenizers. The [installed package test](../tests/fixtures/contracts/operations.json) checks a two-token quote of 38. [Rust tests](../tests/pricing.rs) also cover separate alias rates, sorting and local currencies.

### V-062 · Provider requests could omit examples, schemas or warning details

Claude tool examples now contribute to both the tool estimate and its cacheable prefix. A final text breakpoint includes the same visible output schema as automatic caching. Both forms still leave Claude's private instructions uncounted. The CLI recognizes example-bearing tools when estimating for another model and warns when it drops those examples. Gemini reads nested text schemas in both the REST object and SDK list forms. See the [request controls](../tests/requests.rs) and [CLI detection tests](../tests/cli.rs).

### V-063 · Simple direct Responses inputs could be one token high

The [recording index](../docs/evidence/responses-single.json) covers 38 requests on seven direct IDs with 12 distinct user strings. Attributing six tokens to framing on these inputs corrected the measured difference. The [scope and controls](../docs/studies/route-framing.md#direct-single-user-responses) keep this estimate separate from gateway routes, aliases, tools, prior state and multipart requests.

### V-065 · Message boundaries could change the result of trimming

[Claude request tests](../tests/requests.rs) exercise a three-turn dialogue, an assistant prefill exposed when a tool pair is removed and a split caption truncated to an image alone. The trim path rechecks shapes whose framing can change. A cache marker within a plain text turn selects a prefix without changing the full joined text.

### V-066 · PDF extraction treated layout commands as text

[Media tests](../tests/media.rs) check a page with text-positioning commands and no visible text, both alone and alongside a page with text. For PDF profiles that extract text locally, a page without extractable text now raises the scan warning. A blank page and an unreadable font can trigger it too.

### V-067 · Image resize thresholds depended on floating-point rounding

The [independent size checks](../scripts/verification/resolution.py) use rational scale factors and search for the last whole grid cell. A 1,659 × 1,659 image on GPT-5.4 should yield 3,000 tokens. The previous result was 2,882. Tests also cover original-detail rejections near the patch cap.

### V-068 · Inline media handling lost resolution and rejected valid encodings

[Adapter tests](../tests/request_media.rs) cover URL-safe ProtoJSON, media in function results, nanosecond offsets and explicit PDF resolution. They reject conflicting local and remote sources, known MIME mismatches and unsupported dynamic video reads. [Gemini media estimates](../docs/studies/gemini-media.md) describe unmeasured components.

### V-069 · Dropping history could expose a hidden charge

Keeping the first Claude turn and removing middle turns can change whether prior thinking is hidden or a call is paired with its reply. [Exhaustive comparisons](../tests/claude_tool_chains.rs) check every user/assistant sequence in a five-turn suffix, a changing tool pair and a pinned system message. Trimming searches each type of adjacency and completed tool-loop state separately. Appending text after a text result no longer changes the estimated prefix through its preceding call. A marked zero-token prefix remains visible in batch reports.

### V-070 · Profile and batch could choose different paths from direct Chat

An explicit OpenAI Chat model or Chat Completions batch URL now selects the provider adapter for text arrays. [CLI tests](../tests/cli.rs) include a token crossing adjacent text fragments and different framing for assistant turns. Canonical input without a provider hint retains its original path. The CLI preserves routed model IDs outside a nested batch body. A one-function Chat request with the gateway ID outside the body used to count 116 tokens instead of 32. Mixed contexts and misplaced schemas are rejected at the native wire boundary.

### V-074 · A split prompt hid media tokens in profiles

The text of a system prompt could be counted per fragment while the rendered request joined those fragments. A large enough difference displaced subsequent media charges and could understate per-section audio costs. The [shared renderer](../src/request/templates.rs) now captures contiguous text and media once for both results. [Regression cases](../tests/requests.rs) compare split and whole prompts and preserve the separator after an intervening empty text part.

### V-075 · Empty captions could keep an image over budget

An empty Nemotron caption still costs a separator token. [Trimming](../src/request/trim.rs) now also checks the image without the emptied caption. [Both model sizes](../tests/model_additions.rs) must keep the image at its exact budget, reject one token less and retain a caption that fits.

### V-076 · Verification results could combine different native builds

The [release checker](../scripts/verification/report.py) ties the default inventory, contracts, closed-model and performance results to the same library digest, with a separate Hugging Face build. [Report tests](../scripts/verification/test_report.py) reject mismatched builds, missing requests and altered comparisons.

### V-077 · A synthetic space changed Qwen image prompts

The [Qwen checkpoint comparison](../docs/multimodal.md#qwen-checkpoint-images) uses the original image markers for a single user turn. Eight image-and-question pairs on Qwen3.5-0.8B previously counted as 612 tokens. The expanded prompt and local estimate now agree on 604. Video and hosted processors have separate rules.

### V-078 · A smaller error could hide a missing attachment

In two recorded OpenAI requests the local PDF component costs 1,109 tokens. Removing it from the 1,136-token estimate would bring the total closer to both observed counts, 245 and 52. The [replay](../scripts/verification/recorded_requests.py) now reconciles each breakdown and requires the selected components. The [release tests](../scripts/verification/test_report.py) also reject changed model or endpoint assignments, inconsistent signed differences and equal Gemini pair totals that depart from the reviewed local baseline.

### V-079 · Some BPE splitters dropped bytes between regex matches

Long runs outside the matched alternatives were segmented incorrectly for DeepSeek and Flint. The [splitter](../src/backends/bpe.rs) now distinguishes isolated splits from match-only scans. Comparisons against the pinned Hugging Face tokenizers include mixed scripts, controls and long numeric runs. The [accelerated counter](../src/backends/hf_bpe.rs) only uses its numeric shortcut for eligible split rules.

### V-080 · Template history could carry an incorrect exact label

The [template checks](../tests/user_message.rs) cover LFM's treatment of old and current reasoning and Ergo's handling of a later system message. Ambiguous message boundaries keep estimate quality. A message-level `thinking` trace previously gave 19 and 17 tokens on LFM3 and LFM2.5 where both pinned templates gave 21. The [Chat adapter](../src/request/openai.rs) now rejects that ambiguous field. Use `reasoning_content` consistently in [application inputs](../docs/application.md#structured-requests).

### V-081 · A media selection could disappear during conversion

The [Gemini adapter](../src/request/gemini/media.rs) rejects uncounted page, audio and spreadsheet selections. [Request tests](../tests/request_media.rs) distinguish supported and unsupported video layers. Empty media alone cannot qualify an embedding input just because a template adds tokens.

### V-082 · A recorded body could hide a thinking header

Some otherwise identical Claude requests carry [an interleaved thinking flag](../docs/studies/claude-tool-history.md#request-headers). The replay keeps the measured flag separate from the JSON body. A changed or missing flag invalidates a matching direct receipt. Other beta settings produce a warning.

### V-083 · A reply or citation could be absent from the context budget

[Parallel tools](../tests/claude_parallel_results.rs) pair unique IDs across reordered replies. [Document tests](../tests/request_media/documents.rs) cover citation instructions, source boundaries and references on earlier answers. A cache marker counts only the preceding controls. Unmeasured shapes remain estimates.

### V-084 · An edited summary could hide an accuracy regression

Preparation binds each name to its observed count. The [report checker](../scripts/verification/report.py) rebuilds error summaries from saved local and observed pairs and a pinned baseline. [Tests](../scripts/verification/test_report.py) cover changed counts, groups and metrics.

### V-085 · A nested test module was missing from the Rust package

The source checkout built while the packaged test suite failed to find `tests/request_media/documents.rs`. The package now includes Rust tests recursively. The [consumer check](../scripts/verification/run.py) compiles and runs tests from the built crate.

### V-086 · A generic history charge missed default checkpoint prompts

A three-turn Midm conversation used 538 tokens in the pinned renderer. Its isolated messages and a generic chat allowance accounted for only 37. The [measured history estimates](../docs/studies/user-messages.md#text-history-estimates) use the default or caller-supplied prompt and retain an estimate label. The [regression suite](../tests/user_message/dialogue.rs) checks template and tokenizer digests, rendered counts, ignored inputs and profile totals.

### V-087 · A history could fit after one drop and overflow after two

Removing a named turn can switch the counting method. An earlier system message can also become the initial instruction. On a Qwen3.8 example the first drop brought 41 tokens down to 36, then the second raised the count to 71. The [trimmer](../src/request/trim.rs) searches each range with stable framing and recounts the last turn. [Regression cases](../tests/user_message/dialogue.rs) cover both transitions.

### V-088 · Independent additions could erase known input costs

On the previous candidate, a second Chat function reduced a Terra estimate from 117 to 46 tokens. Two extra turns reduced a GPT-5.5 Responses computer request from 818 to 18. A thirteenth string argument on Sonnet 5.5 reduced 636 to 443. All three switched formulas for content already present. The same examples now produce 117 → 129, 818 → 830 and 636 → 658. These are local consistency checks. Adding characters to a string can still merge tokens, and a new turn can change which prior reasoning a server retains.

The [OpenAI tests](../tests/openai_inputs.rs), [Claude tests](../tests/claude_parallel_results.rs) and [citation tests](../tests/request_media/documents.rs) cross the former thresholds. Check costs by component, including prefixes and warnings.

### V-089 · Compatible Unicode dependencies could prevent a Rust install

A downstream crate requiring unicode-normalization 0.1.26 or unicode-segmentation 1.14.0 could not resolve the exact requirements. The [consumer test](../scripts/verification/fresh_consumer.py) checks each constraint separately and runs a fresh build. [Normalization](../src/backends/unicode16.rs) treats characters unassigned in the reference category table as boundaries when NFC data is newer. It delegates composition to the dependency. On a category update, compare the packed Claude data and the full checkpoint inventory before accepting a new reference. On a segmentation update also check word and grapheme boundaries. The [Unicode stability policy](https://www.unicode.org/policies/stability_policy.html) covers normalization of previously assigned characters. It gives no general guarantee that segmentation stays fixed.

### V-090 · Consecutive PDF text arrays could split a word

A PDF that showed `Hello world` as `[(Hel)] TJ [(lo world)] TJ` cost four extracted GPT-4o tokens instead of three, including the line ending. The [text collector and regression cases](../src/media/pdf.rs) now use literal whitespace, accumulated spacing adjustments and line changes. The [spacing tests](../src/media/pdf/text.rs) compare decoded strings because a missing line break can leave the token total unchanged. Page image allowances are a separate estimate.

### V-091 · A custom added token could hide a later match

A newline marker with `rstrip` enabled and `lstrip` disabled counted two newlines as one token. Hugging Face tokenizers 0.22.2 and 0.23.3 emit two tokens with overlapping offsets. The [matcher](../src/backends/hf_bpe.rs) searches from the end of each literal and tracks absorbed whitespace separately. [Regression cases](../tests/budget/segmentation.rs) check both stripping modes, streaming, fit decisions, offsets and chunk reconstruction.

### V-092 · SentencePiece could put a dummy space on the wrong side

With `treat_whitespace_as_suffix` and `add_dummy_prefix`, a model that can merge `a▁` should count `a` as one token. The prefix shortcut returned two. The [portable processor](../src/backends/spm.rs) delegates suffix placement to the model normalizer. Tests cover one and two words in both modes.

### V-093 · Overflowing protobuf values could pass the SentencePiece loader

The [reader and boundary tests](../src/backends/spm.rs) reject keys wider than 32 bits and varints with more than one payload bit in byte ten. The largest valid unknown field and a full 64-bit value still parse.

### V-094 · Dropping unused SentencePiece pieces changed valid BPE merges

A model can merge `ab` into `abc` even if `ab` is marked `UNUSED`. Skipping that step counted three tokens for one. The [portable processor](../src/backends/spm.rs) now rejects these BPE models at load time. The [native runtime](../docs/application.md#bring-your-own-tokenizer) supports them.

### V-095 · Empty regex matches could duplicate ByteLevel input

A custom `Split` at `(?=b)` in `abc` could cost four tokens instead of two when `bc` merges. The [stage visitor](../src/backends/hf_bpe/stages.rs) advances the search after an empty match independently of the unconsumed input. [Tests](../src/backends/hf_bpe.rs) exercise offsets, inverted splits and early exit.

### V-096 · Standalone word rules disagreed on some Unicode boundaries

Oniguruma treats `½` and `²` as word characters and U+200C as a non-word character. Standalone `\b`, `\B`, `\w+` and `\W+` now use the same [classification and split tests](../src/backends/hf_bpe/stages.rs) as the specialized word scanner. Embedded expressions still depend on their regex engine.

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

The V-017 stress corpus is deliberately adversarial and the intervals covered 88.1% of non-fallback cases. Windows whose normalization loses source offsets now contribute to the same boundary allowance used for engines without spans. A localized high-density block can still fall entirely between windows. Shorter 512-byte windows with 64 to 2,048 strata improved coverage on 1,120 synthetic burst cases from 827 to 1,040. They also increased the 95th percentile relative error on 448 ordinary cases from 2.42% to 3.09% and roughly doubled file reads. Retain the defaults and use the hard context check for admission. Evaluate window placement, coverage, width and extra reads together before changing defaults.

### V-019 · Nova replies include unexplained tokens

The [usage replay](../scripts/verification/holdout.py) matched all four short Bedrock single-user inputs. The four completed Nova replies undercounted by 2, 2, 3 and 5 tokens. Two Grok 4.3 gateway replies matched after separating reasoning. These narrow observations cannot distinguish end markers from tokenizer differences. Seek independently recorded multilingual requests and replies with explicit token boundaries before changing the estimator. Never infer a fixed correction from these records.

### V-020 · AWS publishes inconsistent Nova 2 Lite counts above 16 minutes

The [AWS guide](https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.html) describes 960 sampled frames for long videos but gives 1,200 frames for 20 minutes. Tocolo rejects longer Nova 2 Lite clips until the policy is verified. A direct 20-minute public example that separates video from other input would distinguish 276,480 from 345,600 tokens.

### V-021 · Hosted preprocessing can differ from a public processor

**Reproduce** with a 2,048 × 2,048 image on `Qwen/Qwen3-VL-Embedding-2B`. The default [processor](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda/preprocessor_config.json) caps area at 1,310,720 pixels. The [optional helper](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/blob/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda/scripts/qwen3_vl_embedding.py) overrides it to 1,843,200. These yield different spatial grids. Tocolo implements the former. Video timestamp labels, optional soundtrack extraction and custom query templates can introduce further differences.

**Next check** is an independent set of public, versioned processor fixtures covering both presets, including image downscaling and sampled clip boundaries. Keep the request quality at estimate until the wrapper is known. [Coverage conventions](../docs/multimodal.md)

### V-027 · Regenerating against the latest metadata can remove supported operations

A control run from the December 11 snapshot changed 25 unrelated existing IDs and three pricing entries. The Korean additions were compared with a control using the same upstream file, then applied without rewriting the older entries. See [model gaps and regeneration evidence](../docs/studies/model-gaps.md). Keep the metadata review gate. Before the next full refresh, move verified provider overrides into stable generator inputs and reconcile each price change with its original source.

### V-051 · Published tokenizer counts and gateway accounting can diverge

The [gateway comparison](../docs/live-verification.md#examples-from-real-recordings) checks archived requests and reports the signed difference. In the added sample, two hosts counted the same visible Gemma prompt differently. One Grok 4.3 input in the earlier replay included a reasoning setting and used 123 more input tokens than the generic chat estimate. Seventeen embedding routes matched their checkpoint processors after automatic markers on a single shared input. Keep these observations separate from raw-tokenizer claims. Collect diverse paired requests on the same upstream before fitting any routing-specific overhead.

### V-064 · Requests with tools, thinking or output schemas still need matched controls

The December 13 [offline replay](../docs/live-verification.md#replay-a-larger-public-sample) has 49 of 393 totals low by at least ten tokens, down from 68 on `bb2cf39`. Claude accounts for eight and Gemini for 27. The sample includes repeated prompts. The [preflight comparison](../docs/studies/direct-preflights.md) also found errors on strict tools and prior reasoning. Compare the same prompt with one setting changed, then reserve new inputs before measuring improvement.

For [Claude citations](../docs/studies/direct-preflights.md#claude-documents), the nine archived examples now miss by 29 tokens in aggregate, down from 7,721. The estimate needs further checks on scanned files, page references, dense custom blocks and punctuation across languages. Web search citations require provider state.

### V-071 · Identical Gemini bodies can produce different reported input totals

[Recorded responses](../docs/studies/gemini-media.md#why-a-total-can-still-differ) from the Developer API and Vertex AI diverge on ordinary text, tools, structured output and some media. Keep the SDK-oriented text count. Detailed requests flag the fixed legacy PDF allowance. Before adding endpoint-specific behavior, compare identical bodies directly on each service, verify the returned model version after redirects and separate preflight, generation and cache metrics. A gateway cannot establish which settings either direct endpoint used.

The same Developer API model also classified one PDF differently at [preflight and generation](../docs/studies/direct-preflights.md#what-a-preflight-can-establish). Store the returned modality breakdown when it reconciles with the total. Keep any service-specific experiments outside the default SDK estimate until both services can be checked in the same window.

A [Gemini 3.8 Flash experiment](../docs/studies/direct-preflights.md#gemini-developer-preflight-experiment) matched all 16 new Developer preflights. Keep the SDK estimate as the default. Before choosing an interface, distinguish the serving platform and the operation being predicted. Check paired generation on new requests and test the same settings against Vertex AI.

### V-072 · Final usage can include work missing from the input

A [broader Responses and Chat comparison](../docs/studies/openai-requests.md#separating-input-from-hosted-work) found 21 direct requests with visible evidence of hosted work or continuation. Those cases account for 247,425 tokens of accumulated error. Keep these separate from preflight calibration. For [reasoning history](../docs/studies/claude-tool-history.md#thinking), investigate whether previous usage and a verified retention policy can improve forecasts. Do not infer retained context from the size of a signature.

### V-073 · PDF page estimates can dominate the OpenAI request error

The [Responses comparison](../docs/studies/openai-requests.md#pdf-uncertainty) now includes separate detail and layout estimates. Chat and uncertain pages still fall back to a fixed allowance. Keep testing multi-column files, diagrams, crop transformations and mixed returned attachments. Compare against the appropriate endpoint and include image controls.

The [figure controls](../docs/studies/direct-preflights.md#figures-on-a-page) also cover partial scans and simple charts. The current layout reader can still miss a patch row when a caption changes the content bounds. The [regressions](../tests/request_media/documents.rs) keep uncertain pages on a separate fallback and count text from those pages when determining whether the file is empty.

## Improvements to consider

- **Recheck time-limited rates.** Google [lists a price change](https://ai.google.dev/gemini-api/docs/pricing#gemini-3.8-flash) for Gemini 3.8 Flash on January 1, 2027. Refresh the price snapshot at the effective date and keep historical comparisons tied to the original table.

- **Expand typed calls beyond operation parity.** The current matrix exercises every JSON operation. More direct wrapper tests should target optional arguments, large integer costs and concurrent disposal.
- **Review Korean framing separately.** The [Korean study](../docs/studies/korean-tokenizers.md) covers an original 20 checkpoints and four further Kanana profiles. A.X default user turns and explicit KURE-v3 query and passage prefixes have replay fixtures. Verify KURE-v2 query expansion, further chat templates and model-specific media separately.
- **Stage further dependency upgrades.** The compatible Cargo update on December 11 left `base64`, `imagesize` and `fancy-regex` outside the current ranges. Test these separately against malformed encodings, media dimensions and scanner parity. Keep the independently pinned Python Tokenizers oracle until a separate reference refresh is reviewed.
- **Measure tail latency.** Compare parallel and serial throughput under sustained contention and separate application-owned thread pools. Short prompts and statistical sampling need separate baselines. Keep changes to the shared scanner conditional on exact parity across thread counts.

- **Generate coverage claims from the executed inventory.** Already-present corpus regression tests can stop at the first unprovisioned tokenizer. Publish missing, failed, independently verified, and local-replay-only outcomes separately. Distinguish CI job success from actual coverage of a named capability.
- **Preserve source differences for reconstructed estimators.** DashScope ranked text, the Gemini 4 reconstruction and Grok's ASCII word method have distinct processing on top of their pinned bytes. Strengthen agreement evidence at the exposed operation and model revision. Continue to label the local fingerprint as such.
- **Use dated, grouped evidence for provider accuracy.** The 50 diagnostic prompts are shared across many routes. Record their deduplicated text count and provider-observed errors alongside route/fixture executions. The observed maximum undercount can matter more to budgeting callers than a mean.
- **Make evidence expiration explicit for hosted estimates.** The latest public SDK and processor can be checked cheaply. A dated provider recording answers a different question. Record a new evidence date and cohort when a current model alias moves, keeping the previous release's measurements available for comparison.
- **Keep measurement units in binding contracts.** The catalog now distinguishes audio tokens, encoder positions, codec frames and placeholders. Exercise units wherever applications use a count for admission or cost. The inventory compares advertised audio units with actual results for every supported direction.
- **Verify platform-specific install results.** The release workflow requires a matching receipt for each native archive. Before publishing, inspect a dry run on Windows, macOS and both Linux architectures, including the repaired manylinux wheels.
- **Track the cost of verification itself.** The first two full local runs spent roughly six minutes apiece in the Rust matrix. Use the monthly history to identify duplication before adding another mandatory lane. Record human maintenance time separately from machine time.
