# Architecture and accounting contract

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img alt="One local Rust counter handles full counts or text sampling, then returns a count, unit, quality and method." src="assets/architecture-light.svg" width="860">
</picture>

## Package boundary

Each counter reuses an immutable tokenizer engine. Its optional [recount snapshot](application.md#edited-documents) belongs to that counter and can retain one edited revision. Preparation resolves a model ID (exact, case-insensitive, gateway/provider-prefixed, or dated-snapshot fallback) in a sorted, embedded registry, selects a backend, verifies any configured local artifact, and initializes its tokenizer. The two bundled BPE rank tables initialize lazily and share their dictionaries across callers. A CounterPool shares verified immutable engines within one cache directory. Its keys include the digest and format-specific configuration. Concurrent opens for different keys can load independently. Retain counters across requests, and share a Rust counter with an Arc when multiple threads use the same model. Reopening a counter after installing a new artifact picks up the new capability.

The CLI calls the same Rust methods as an embedding application. Native adapters hold opaque counter handles across calls. Ordinary text travels through a pointer and UTF-8 byte length, including embedded NULs. The v2 scalar and batch operations write integer counts into caller-owned storage. A batch uses cumulative UTF-8 byte offsets. Rich results and errors use owned JSON. Richer operations use a tagged JSON request. Python, Ruby, Swift, and Go synchronize deterministic close against concurrent in-flight readers; Node provides deterministic `close()` plus `Symbol.dispose` (`using`) and a finalizer; C++17 manages handles via move-only RAII `unique_ptr` wrappers. The C header specifies pointer ownership and lifetime. There are no sockets, API keys, runtime downloads or model-weight loads in the counter. [C interface](../bindings/include/tocolo.h)

### Tokenizer construction and execution

Build the lookup tables and decide which shortcuts are valid when opening a counter. Keep model-specific checks out of the per-token loop.

| Format | Where to make a change |
| --- | --- |
| Hugging Face `tokenizer.json` | [BPE loading](../src/backends/hf_bpe/load.rs) preserves merge ranks across sliced and fully deserialized JSON. [ByteLevel](../src/backends/hf_bpe/build.rs) and [Metaspace](../src/backends/hf_metaspace_bpe/build.rs) check when a vocabulary hit can safely count as one token. [WordPiece](../src/backends/wordpiece.rs) and [Unigram](../src/backends/unigram.rs) share added-token preparation with BPE. The pinned files run in pure Rust. Enable `hf-tokenizers` for [reference tests](studies/proxy-coverage.md). |
| SentencePiece `.model` | The [portable loader](../src/backends/spm.rs) reads the normalizer and frozen pieces. The [BPE builder](../src/backends/spm/build.rs) uses the same piece and collision checks in serial and parallel. A priority queue orders adjacent merges. See [custom models](application.md#bring-your-own-tokenizer) for the C++ option. |
| Tekken or `.tiktoken` | [Ranked BPE](../src/backends/ranked.rs) uses the model’s vocabulary limit and splitting pattern. Kimi also bounds runs and Unicode-scalar windows before ordinary encoding. |

With `parallel`, the [scheduler](../src/backends/mod.rs) chooses a target number of chunks. Each engine may return fewer cuts to protect token boundaries. For ByteLevel, [split selection](../src/backends/hf_bpe/parallel.rs) distinguishes raw, ordinary and normalized input. The [stage visitor](../src/backends/hf_bpe/stages.rs) must preserve byte offsets even for empty matches.

When changing a fast path, exercise both sides of its eligibility check. Confirm a test actually takes the shortcut or makes a cut, then compare counts and offsets to the serial or reference implementation. The [budget tests](../tests/budget.rs) cover long documents and pinned tokenizers. Measure opening a counter separately from reusing it, alternate the old and new builds, and include single-worker runs.

### Reuse and repository boundaries

Keep the core library, CLI, adapters and their contract fixtures on one revision. A model's tokenizer selection affects token spans, streaming joins, budget checks and edited-document reuse. The same catalog also resolves media rules, context limits, price aliases and provider templates. Maintaining separate versions of these rules would create new opportunities for drift.

| Component | Boundary to preserve |
|---|---|
| Tokenization and model resolution | Keep engine selection, quality, artifact verification and pool identity together. Exercise both missing pins and replacement after eviction. |
| Applications and bindings | Consume the public counter API or versioned C ABI. Avoid reimplementing counting policy in a client. |
| Offline tooling | Keep acquisition, calibration, benchmarks and publishing outside the counting path. Ship only the selected runtime and data. |
| Potentially reusable utilities | Start with the batch packing functions in [budget.rs](../src/budget.rs). They consume item sizes, limits and planning constraints. Media header readers and integer money arithmetic are other candidates. |

For a second application, first isolate the needed logic in a private module with focused tests and keep public re-exports stable. A workspace crate becomes worthwhile when two real consumers need the same unit without the catalog or tokenizer dependencies. A separate repository makes sense when that crate also needs independent releases or ownership.

### Maintaining native clients

[Java and Kotlin](../bindings/jvm/README.md) share a Java API with two bridges to the C ABI. Use the JNA build on Java 17–21 or the Foreign Function and Memory build on Java 22 and later. The [C# adapter](../bindings/dotnet/README.md) targets .NET 10. Both managed packages load a separate native library.

Ship each adapter with the matching Tocolo native library. Go and Swift resolve new entry points at link time. Dynamic adapters can still count plain text with an older compatible library, but a new operation such as `rerank_pair` may be unavailable. Keep the WebAssembly binary and its generated JavaScript together from the same build.

The [C header](../bindings/include/tocolo.h) defines the shared native interface. The checked-in Python ctypes, Node Koffi and Ruby Fiddle declarations come from Clang's view of this header. Run `python3 scripts/generate_abi.py --check` from a checkout to verify them. Python uses the generated argument and result types for native calls. Its public methods handle lifetimes, exceptions, calibration and batching. The [UniFFI experiment](studies/binding-comparison.md) compares two ways of passing strings from Python and Swift to the same Rust library.

The [default wheel](examples.md#python--nodejs--typescript) for standard CPython on macOS and Linux bundles one shared library. Windows and free-threaded builds use a separate ctypes wheel. A private PyO3 bridge clones the Rust counter under a live C handle lease, sharing the tokenizer. The bridge uses the C ABI’s Rust request parser and dispatcher. Both Python recount entry points use the same cloned reader, so they share one revision cache. Calls keep input strings alive and release the interpreter lock while counting. Close waits for active readers. External libraries always use ctypes. The extension has a separate Cargo workspace so it adds no dependencies to Rust or WASM consumers.

### Recounting edits

The [editor path](application.md#edited-documents) compares whole cached regions from the beginning and end. A byte match alone is insufficient. Each join must still be an independent tokenization boundary in the new text. A former first or last piece cannot be reused in the middle because some engines change their framing. The middle is recounted with the same boundary checks and head and tail handling as streaming. Repeated edits coalesce short pieces to keep index growth proportional to input size. The [DashScope SDK route](studies/qwen-recount.md) normalizes to NFC and recomputes its newline-aware windows before looking for reusable regions. A region crossing a new window boundary must be counted again.

Each counter owns a bounded cache behind a lock. Ordinary counting never takes this lock and clones start without a document. Exactness here means agreement with the same local full-text call. Absolute provider accuracy still depends on the model and tokenizer.

## Count quality and units

| Quality | Interpretation |
| --- | --- |
| exact | Length of the token sequence for the selected local operation. For raw text this covers the configured encoding. For supported checkpoint prompts and reranking pairs it also covers the specified formatting. It makes no promise about a hosted service's hidden instructions or billing. |
| formula | Evaluation of a documented media sizing or accounting rule for a supported model and detail setting. Rounding or future service changes can affect observed usage. |
| estimate | A reconstructed Claude tokenizer, Google local reference, a published checkpoint selected for a hosted route, a family mapping inferred from public usage, a general or workload-calibrated proxy, an audio duration estimate, or a PDF estimate with assumptions about provider extraction and rendering. |

OpenAI encodings use ordinary text by default, including literal control strings like `<|endoftext|>`. Hugging Face JSON tokenizers retain the configured normalizer and added-token matcher with padding, truncation and automatic special tokens disabled. The catalog can apply a checkpoint-specific [split rule](multimodal.md) from the tokenizer configuration. A custom tokenizer loaded from JSON alone uses the rule in the file.

The `unit` field describes what was counted. In particular, encoder positions and codec frames are different from billable language tokens. See the [media guide](application.md#media) for the complete unit list.

A standalone BPE count is sensitive to boundaries. Concatenate text before counting when the target tokenizer will receive a single string. For a formatted chat, pass the actual rendered template if available and account for any control tokens separately. For embeddings, include instruction prefixes when the application supplies them. For a supported reranker, [`rerank_pair`](application.md#reranking) selects the checkpoint’s default text format and counts one complete pair. Reasoning model support measures input only.

Structured counters, budgets, overrides and media buffers are documented in the [application guide](application.md). The FFI also accepts these tagged request shapes. All paths are local to the embedding process.

```json
{"op":"text","text":"hello"}
{"op":"image","width":1024,"height":1024,"detail":"high"}
{"op":"image_file","path":"sample.png","detail":"auto"}
{"op":"rerank_pair","query":"refund policy","document":"Returns are accepted within 30 days."}
{"op":"audio","frames":24000,"sample_rate":24000,"direction":"output"}
{"op":"wav_file","path":"clip.wav","direction":"input"}
{"op":"pdf_file","path":"sample.pdf"}
```

The examples are independent JSON objects. Text accepts an optional calibration object. Image detail defaults to auto. A normal result contains tokens, quality, and method. A PDF result contains `tokens`, `quality`, `pages`, `visual_allowance`, `extracted_text`, and optional `scanned_warning` (true when extraction yields no tokens, a page has no extractable text, or an entire font lacks a usable mapping). `extracted_text` is null for the Gemini page-only contribution. FFI errors contain an error string. The Rust interface exposes typed errors.

Audio counts a contiguous clip by its PCM sample frames and sample rate. Realtime rates, native audio encoder positions, and semantic codec frames each have their own method label. The WAV path reads metadata and checks the declared sample data length. [Speech units and model coverage](studies/speech-and-frontier.md)

## Evidence and catalog maintenance

The [model inventory](models.md) summarizes the embedded registry. Several IDs can share tokenizer bytes while requiring different segmentation or vocabulary settings. Hosted aliases can change after a release. The [price sheet](../data/pricing.json) records the [models.dev](https://models.dev/) snapshot digest and additional rate sources.

Review the diff from the [catalog generator](../scripts/build_catalog.py) before accepting changes. Run `python3 scripts/model_inventory.py --update-readmes` to regenerate the inventory and translated introductions, then `python3 scripts/build_site_data.py` to refresh the site. The build embeds the reviewed JSON, so catalog changes require a package release.

[Gateway names](../data/openrouter_aliases.json) resolve only with an explicit `openrouter/` prefix. They do not add catalog entries. When reviewing a change, check the endpoint, provider release and canonical slug. The planner checks the current slug or checkpoint for entries in the corresponding groups. For example, [Alibaba moved Qwen3.8-Max to the September 2 snapshot](https://www.alibabacloud.com/en/notice/model_studio_update_notice_for_qwen38max_models_863?_p_lc=1). The mapping is specific to `qwen/qwen3.8-max-0902`. Prime and batch are separate listings.

OpenAI exact text mappings follow the published tiktoken model table, including its GPT-5 family prefix. The [GPT-6 profiles](models.md#openai) distinguish measured estimates from inherited configurations. Claude has changed its tokenizer across releases and its official counting interface accepts full provider requests. The current counter selects a measured Claude vocabulary and boundary profile for the catalog ID. The estimated content contribution subtracts the single-user frame while preserving its effects on the text boundaries. Empty input returns zero. See the [reconstruction evaluation](studies/reconstruction.md). [OpenAI model mappings](https://github.com/openai/tiktoken/blob/79dc2c0533685b893616c78160b5d9e40876e724/tiktoken/model.py) · [Claude token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting)

For a new open-weight tokenizer, pin the upstream commit, byte length, SHA-256 and model-card license. Install and exercise the pinned tokenizer.json before accepting the mapping. Deduplication uses the byte digest. A matching tokenizer from a checkpoint identifies its raw encoding, while hosted aliases may drift over time. Gemini 2.5 Pro, Flash and Flash Lite use the Gemma 3 SentencePiece model. Gemini 3.5 Flash, 3.1 Flash Lite and 3.1 Pro Preview have optional Gemma reference mappings taken from Google's local tokenizer loader. They retain estimate quality. [Artifact registry](../data/artifacts.json) · [Google local tokenizer loader](https://github.com/googleapis/python-genai/blob/d4c3c9efa278a0022392baf8386b0a0e4dec5125/google/genai/_local_tokenizer_loader.py)

## Media

Kimi’s image method returns the visual embedding positions from the checkpoint image processor. Both generations use 14-pixel patches merged in 2 × 2 groups. K3 allocates a larger pre-merge patch budget than K2.6 and K2.7 Code. [Checkpoint validation and example counts](studies/kimi-processors.md)

Mistral image profiles count the complete merged patch grid, including one terminator per row. The Voxtral TTS speech request counts its named preset along with the text and control positions. A 24 kHz reference clip has a separate input formula, and output audio uses an estimated semantic-frame rate. [Mistral processor measurements and units](studies/mistral-processors.md)

[Gemini 3 and 4](studies/gemini-media.md) generation profiles use whole visual cells within a resolution budget. The native adapter retains explicit PDF resolution and submillisecond clip offsets. It shares inline media decoding with function results. The generation and embedding profiles are independent.

The [shared PDF parser](../src/media/pdf.rs) bounds input, page, decompression and extraction work. It visits a page while its text buffer is live. [Claude](../src/request/anthropic/documents.rs) counts citation chunks there. [OpenAI Responses](../src/request/openai/pdf.rs) uses the page's drawing operations to distinguish simple scans from other layouts. The standalone PDF operation has no endpoint context. Preserving the native request is essential when comparing hosted estimates.

Gemini Embedding 2 has fixed image and PDF page budgets. Audio counts use elapsed clip duration. Cohere Transcribe uses encoder positions and the Gemma 4 audio checkpoints use language-model placeholders. Each result identifies its method. [Per-model formulas, limits and reference measurements](studies/speech-and-frontier.md#cohere-transcribe-and-gemma-4)

OpenAI calculations apply to native image inputs for the listed vision models. Tile-based models fit a maximum bounding box, reduce the short side when needed, count covering tiles, and add base tokens. Patch models apply the model/detail pixel limit, optional patch budget, patch rejection limit, and billing multiplier in that order. For instance, GPT-6 Astra high detail reduces 2048 × 2048 to 2,500 patches and returns 3,000 tokens. Original detail on the same model can reject large images. Other GPT-6 variants need individually verified rules. File-header dimensions are used as supplied, assuming the same displayed dimensions reach the provider. [OpenAI vision rules](https://developers.openai.com/api/docs/guides/images-vision)

Claude uses a 28 × 28 patch grid. The standard and high tiers have separate padded edge and token limits. Tocolo searches for the largest fitting aspect-preserving size before counting patches. A 1920 × 1080 image contributes 1,560 tokens on standard and 2,691 on high. Native Claude PDFs use local selectable text plus the standard-tier maximum image allowance per page. That allowance can overstate the visual contribution. Differences in OCR, extracted text order, and missing font mappings can move the overall estimate in either direction. Gemini 2.5 default native PDF processing uses a flat 258 tokens per page. Each rule covers an input contribution and excludes message envelopes, pricing, and cache discounts. [Claude image tiers](https://platform.claude.com/docs/en/build-with-claude/vision) · [Claude resizing](https://platform.claude.com/docs/en/build-with-claude/vision-coordinates) · [Claude PDF processing](https://platform.claude.com/docs/en/build-with-claude/pdf-support) · [Gemini document processing](https://ai.google.dev/gemini-api/docs/document-processing)

## Workload calibration

Applications that already have comparable raw-content measurements can fit a model-specific scale offline. Prepare separate training and holdout JSONL files with records like `{"text":"hello","tokens":1}`. Use the same model snapshot and serialization on both sides. A full request's reported usage can include fixed overhead that biases a raw-text scale.

```sh
python3 scripts/calibrate.py claude-opus-5-5 train.jsonl holdout.jsonl
```

For complete request measurements, pass `--user-message` to fit the single-user method and pass its profile to `user_message` in Python, `userMessage` in Node, or `calibrated_user_message` in Rust. Raw and complete-message profiles have distinct method identifiers. [Evaluation on held-out Gemini requests](studies/reading-validation.md#workload-calibration-for-gemini)

The script uses the installed Python binding. It returns a profile and baseline/calibrated weighted absolute percentage error as fractions. Inspect the held-out errors before choosing a profile. Pass its profile object to Python or Node as the second argument to text, or deserialize it as Calibration in Rust and call calibrated_text. A profile applies only to its recorded model and proxy method. Results retain estimate quality. No customer measurements or provider-derived calibration coefficients ship with Tocolo.

## Related projects

MikTik already offers multi-backend counting in Rust. Hugging Face Tokenizers and tiktoken provide reusable encoding implementations. Tocolo adds a versioned, source-linked catalog, checked artifacts, explicit exactness, model-specific media accounting and native consumer packages around those pieces. [MikTik](https://docs.rs/miktik/) · [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) · [tiktoken-rs](https://github.com/zurawiki/tiktoken-rs)
