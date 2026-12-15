# Application integration

## Counter lifetime

**Open a counter at startup, reuse it across requests and close it at shutdown.** Constructing a fresh counter can reread a vocabulary, verify its digest and rebuild lookup tables for every call. Keep separate counters when the model, tokenizer, cache or strictness differs.

| Workload | What to keep alive |
|---|---|
| One model in a service | One counter per configuration. Use the integer fast path after checking the method and quality. |
| Many independent inputs | A counter for the whole job. Send groups of inputs to `text_batch` in order. |
| Many models sharing a tokenizer | A `CounterPool` for the cache directory and a counter for each frequently used model. |
| Repeated edits | A [recount counter per document](#edited-documents). Its index retains text, so isolate sessions and tenants. |
| Pieces of one incoming response | A separate stream for each response. Adding independent chunk counts can miss tokens spanning a join. |

Pools share engines when the digest, format, vocabulary and segmentation options match. A pool avoids reparsing, while reusing the counter also avoids handle setup. Rust, C, C++17, Python, Node/TS, Swift, Ruby and Go expose pool operations. In other bindings keep the counters directly.

Create separate pools for isolated caches. Retry failed opens after provisioning. To pick up a changed file, evict the engine or create a new pool, then reopen the affected counters. Existing counters keep their engines even when the pool is cleared or closed.

To [measure setup costs](../scripts/verification/pool_speed.py) in your application environment, install the Python binding and run `python3 scripts/verification/pool_speed.py --cache ./tokenizers gpt-4o intfloat/multilingual-e5-base` with the listed artifacts available. The script checks identical results and reports separate warm medians for a fresh counter, a pooled open and a reused counter.

### Install a tokenizer

The CLI reads `TOCOLO_CACHE` and has a default cache directory. **Pass the cache directory explicitly in your application.** With no cache, a counter can return an estimate even after a successful CLI install. Use `exact_text` to reject that fallback.

For example, inspect the pinned Ergo revision and license with `tocolo --cache ./tokenizers cache status Amazon-FMR/Ergo`. External tokenizers have [their own terms](../NOTICE). After checking the model card, run `tocolo --cache ./tokenizers cache install Amazon-FMR/Ergo` once on a connected machine. For offline setup, append `--file /path/to/tokenizer.json` to install a matching local copy or [import a cache bundle](examples.md#cli--offline-tokenizer-cache).

Use `Options { cache: Some("./tokenizers".as_ref()), exact_text: true }` in Rust, `{ cache: "./tokenizers", exactText: true }` in Node or `cache="./tokenizers", exact_text=True` in Python. Relative paths resolve from the application's working directory.

```python
from tocolo import CounterPool

with CounterPool("./tokenizers") as pool:
    with pool.open("Amazon-FMR/Ergo", exact_text=True) as ergo:
        print(ergo.text_batch(["hello", "hello again"]))
```

Use `text_batch` for integer counts in input order. Call `text` once on a representative input to check the counter's method and quality. Single text, raw batch and media buffers preserve embedded NULs.

`exact_text` applies to raw text. Check the returned quality and warnings again for each structured request. For example, a [checkpoint chat history](studies/user-messages.md#text-history-estimates) can include hundreds of default prompt tokens or omit an instruction under its default template. Use `chat_detailed` to see those warnings.

### Resolve a model ID

Use `models()` to list the catalog. To inspect one entry, call `model_info(id)` in Python or Rust, or `modelInfo(id)` in Node.

- Preserve case when copying model IDs. `moonshotai/Kimi-K3.1-Pro` selects the installable checkpoint, while `moonshotai/kimi-k3.1-pro` selects a hosted estimate. The same distinction applies to Kimi K2.7 Code.
- Lookup tries the exact catalog ID first, then a case-insensitive match and matching provider prefixes. For example, `openai/gpt-4o` and `openrouter/openai/gpt-4o` resolve to `gpt-4o`. The conflicting prefix in `anthropic/gpt-4o` is rejected.
- Keep the gateway prefix for [reviewed OpenRouter names](../data/openrouter_aliases.json). For example, `openrouter/anthropic/claude-sonnet-4.6` resolves to `claude-sonnet-4-6`. The [gateway's April Flash](https://openrouter.ai/deepseek/deepseek-v4-flash) maps to `deepseek-ai/DeepSeek-V4-Flash`. The [native name](https://api-docs.deepseek.com/quick_start/pricing/) `deepseek-v4-flash` points to V4.1 Flash 1017. The same distinction applies to Pro and Vision Exp.
- Keep the actual request ID and upstream alongside the resolved ID. Check the route's limits, price and prompt format separately. For example, [Liquid's LFM2.5 checkpoint](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/blob/3dc4cd09c9a2a99e1e819693e79d3aba5e9bb4f2/README.md) supports 131,072 tokens, while [OpenRouter](https://openrouter.ai/liquid/lfm-2.5-24b-a2b) lists 128,000 for its deployment. The [validation planner](live-verification.md) separates free, batch and moving names.
- An unrecognized dated snapshot (`-YYYY-MM-DD` or `-YYYYMMDD`) can map to the base model. Its quality drops to `estimate` and its method starts with `snapshot_alias:`. Use `exact_text` to reject this fallback. If a request names an unknown snapshot, open a counter for that snapshot before counting the request. A base-model counter rejects the mismatch. In Rust, `counter.matches_model(id)` also accepts reviewed aliases.
- For a private fine-tune or an unlisted checkpoint, [load a local tokenizer](#bring-your-own-tokenizer).

### Parallel work

With the optional `parallel` feature, `text_batch` distributes sufficiently large batches across workers. Eligible BPE, Claude and SentencePiece engines can split inputs of at least 64 KiB at safe boundaries. When callers compete for Rayon workers, excess inputs can run on the calling threads. Benchmark concurrency and single-call latency separately. Limit application concurrency directly if total CPU use matters.

## Edited documents

Use `counter.recount(current_text)` for successive versions of a document. It returns the same count, quality, method and unit as `counter.text(current_text)`. Supply the full current text, including line endings. Use a separate counter for each editor or tenant. Call `recount("")` to drop the cached document. Earlier recounts may still finish, but cannot put it back. Clearing the cache does not securely erase memory. [Methods by language](bindings.md)

```rust
let counter = tocolo::Counter::new("gpt-4o", Default::default())?;
let draft = "A paragraph of text.\n".repeat(1_000);
let before = counter.recount(&draft)?;
let revised = draft.replacen("paragraph", "section", 1);
let after = counter.recount(&revised)?;
assert_eq!(after, counter.text(&revised)?);
counter.recount("")?;
```

The first call builds a local index. Recount scans unchanged bytes and tokenizes only the changed region between safe boundaries. The current implementation retains one eligible UTF-8 document from 4 KiB through 4 MiB. Shorter or larger inputs and inputs without usable boundaries go through ordinary counting. Raw input storage belongs to the handle, never to the pool. Use ordinary `text` for sensitive inputs that should not persist. A recalculation cannot upgrade an estimated model to exact. The [DashScope boundary study](studies/qwen-recount.md) shows how edits can move tokenizer boundaries even in unchanged text.

For the CLI pass a JSON array of successive revisions to `tocolo text-batch gpt-4o --recount`. For JSON clients use `{"op":"recount","text":"full revision"}` on the same counter. A single CLI invocation shares the index across the array. Use streaming for append-only byte chunks, and the structured request methods for provider templates, tools and media.

## Choosing a counting path

Use a full pass for individual prompts, billing comparisons and decisions near a context limit. Set `exact_text` to reject routes without a verified local text tokenizer. Always inspect the result's quality and unit. `Exact` covers the specified tokenizer operation, `Formula` uses a documented rule, and `Estimate` can include an inferred tokenizer or template. A full count on a hosted model can still be an estimate. Counting a structured request can also have a different quality from counting its raw text.

If you only need a yes/no budget decision, `fits` can stop early. For incrementally arriving text, use a stream counter so tokens crossing fragment boundaries are accounted for. For large documents, [sampling](#sampling-and-context-limits) trades accuracy for less work.

For an OpenAI-compatible payload, pass the original object to `chat_detailed` or `openai_responses`. Canonical conversion loses the distinction between a string and a one-item content list. It also drops template options. With explicit reasoning or template controls the adapter counts the default rendering, reports `estimate` and adds `chat_template_options_not_modeled`. If you have the actual renderer, tokenize its output using the same special-token policy as the server. [Checkpoint examples](studies/user-messages.md#checkpoint-specific-verification)

For a recurring workload on an estimated route, `Counter::calibrated_text` and `Counter::calibrated_user_message` apply a scale bound to the model and method. Fit raw text and complete requests separately with `scripts/calibrate.py` from the repository. Evaluate on separate examples from the same workload and check undercounts as well as average error. Calibration remains an estimate.

### Bring your own tokenizer

Use `Counter::from_tokenizer_file` or `Counter::from_tokenizer_bytes` for a private or newly released tokenizer. Choose `CustomFormat::HuggingFaceJson`, `Tiktoken { pattern }`, `Tekken` or `SentencePiece` and enable the corresponding backend. Pin the file digest and verify edge cases against the originating implementation. For tiktoken, supply the matching pre-tokenization regex. A custom counter describes that local text tokenizer only. Provide context limits and pricing separately, and validate any chat or media formatting in the application. For a catalog entry, `Counter::from_artifact_bytes` checks the registered digest.

For SentencePiece BPE models with `UNUSED` pieces, the portable loader returns `Error::Unsupported`. These pieces can join a larger token during merging but must be split again if they survive to the end. Rust callers needing this behavior can select the Google C++ runtime with `default-features = false, features = ["native-spm", "fs"]` in the dependency. Add other required features explicitly. Enabling both implementations selects `portable-spm`.

For a custom ByteLevel BPE, compare splits as well as totals on representative Unicode text. Standalone `\b`, `\B`, `\w+` and `\W+` follow the default Hugging Face Oniguruma word classes. Other regex engines and more complex expressions can split the same text differently.

## Reranking

A search system can retrieve candidates with an embedding model and then use a reranker to score each candidate against the query. Budget each pair separately. The query, separators and any default instruction are repeated for every document. Tocolo counts the input. It does not produce relevance scores.

Install the [reranker's tokenizer](models.md#rerankers) once. For example, run `tocolo --cache ./tokenizers cache install cross-encoder/ms-marco-MiniLM-L6-v2`. Then use the same counter for all candidates.

```python
from tocolo import Counter

query = "refund policy"
documents = ["Returns are accepted within 30 days.", "Shipping takes two days."]
with Counter("cross-encoder/ms-marco-MiniLM-L6-v2",
             cache="./tokenizers", exact_text=True) as counter:
    lengths = [counter.rerank_pair(query, doc)["tokens"] for doc in documents]
    assert lengths[0] == 13
    fits = [counter.check_context(n)["fits"] for n in lengths]
```

For the first candidate the two strings alone cost 10 tokens on MiniLM. The three sequence markers bring the pair to 13. On BGE reranker v2 M3 the same strings cost 11 and the pair costs 15. On Qwen3 Reranker 0.6B they also cost 11, but its default instruction and chat framing bring the total to 83.

Use `Counter::rerank_pair` in Rust, `rerankPair` in Node or the JSON operation `{"op":"rerank_pair","query":"refund policy","document":"Returns are accepted within 30 days."}`. The CLI accepts `tocolo --cache ./tokenizers rerank-pair cross-encoder/ms-marco-MiniLM-L6-v2 "refund policy" --file policy.txt`. Check `capabilities.rerank_pair` before dispatch. This operation requires the installed checkpoint and returns a count before padding or truncation.

- KURE Nano, BGE, MiniLM, GTE and Hindsight use the tokenizer's pair processor. Multilingual mMARCO MiniLM and GTE Multilingual insert four markers. English MS MARCO MiniLM, GTE ModernBERT and Hindsight insert three. Both GTE examples truncate at 512 tokens within an 8,192-token window.
- [Voyage](https://docs.voyageai.com/docs/reranker) `rerank-3`, `rerank-3-lite`, `rerank-2.5` and `rerank-2.5-lite` count the query and document independently and add their lengths. Sum the pair counts for the batch. Check the 8,000-token query limit, 1,000-document limit and 600,000-token batch limit separately. The catalog checks the 32,000-token pair window. The API may truncate oversized inputs.
- KURE Base and NVIDIA Agent Context Aware use the default prompt. Include any agent trace in the supplied query.
- Qwen3 follows the Transformers example with single newlines. Its example truncates at 8,192 even though the model window is 32,768. Enforce your serving limit separately.
- Nemotron 3.5 uses its text query and document template. Llama Nemotron v2 uses the single sequence in its model card. Image pairs, custom instructions and service-specific truncation are outside these defaults.

For a custom prompt, count its actual serialization with the matching tokenizer. The [independent reference check](../scripts/eval/verify_rerank_pairs.py) reproduces the [default examples and window boundaries](../tests/fixtures/rerank_pairs.json) from pinned tokenizers, templates and a model card. Use `--list-sources` for the expected paths and hashes, then run with `--cache ./tokenizers --sources ./references`.

## Structured requests

Pass one request format at a time. `profile` and `batch-jsonl` reject mixed input fields such as `messages` with `contents`. Use the dedicated adapter when two formats look alike. A Gemma Chat system message sent as a list of parts can have different spacing from a canonical system message. Include the matching `model` in Chat JSON to preserve that distinction during CLI detection. Keep context fields and schemas inside the batch `body`, `params` or `request` object. An outer model ID is used when absent from the body. For OpenAI-compatible gateways use a relative path and the full routed model ID. Conflicting outer and inner OpenAI model IDs fail unless `--override-model` explicitly changes the target. For an assistant trace, supply either `reasoning` or `reasoning_content` as a string.

Use `Counter::count_request(&Request)` for a canonical, provider-agnostic request (`system`, multi-turn `messages`, `tools`, `response_format`, and inline image/audio/PDF/video parts) returning a `RequestCount` with an itemized `breakdown` (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`) plus top-level `cached_input_tokens` and `warnings`. Provider adapters also accept API JSON payloads and ignore sampling fields such as `temperature` and `top_p`.

| Adapter | Scope | Result |
| --- | --- | --- |
| `chat` / `chat_detailed` | All OpenAI chat models (`gpt-4o*`, `gpt-4.1*`, `gpt-5*`, `gpt-6*`, `o1`/`o3`/`o4-mini`), Amazon Ergo, and open-weight chat families (Qwen/ChatML, DeepSeek, GLM, Mistral Tekken, Kimi, Gemma 4, LiquidAI LFM). Supports `system`/`developer`/`user`/`assistant`/`tool` roles, `tool_calls`, nested JSON Schema tools, `response_format`, and inline base64 images and audio (`wav`/`mp3`/`flac`/`ogg`/`opus`) | Tocolo reproduces both OpenAI Cookbook examples and the pinned Ergo fixtures. Check the returned quality for your specific model and message shape. [Routed requests](live-verification.md#examples-from-real-recordings) can differ. |
| `openai_responses` | OpenAI Responses API (`instructions`, string or item-list `input`, `function_call`/`function_call_output`, `tools`, `text.format`, inline images/files) | Uses [observed single-user framing](studies/route-framing.md#direct-single-user-responses) for supported plain-text inputs. See the [direct endpoint estimates](studies/openai-requests.md) for multi-turn text, function calls and schemas. |
| `anthropic_messages` / `anthropic_messages_detailed` | All 20 Claude IDs, including 18 measured single-user profiles. Supports top-level `system`, client tools and results, thinking history, inline images and documents. | [Estimates and known omissions](studies/claude-messages.md) vary with model version and request shape. Use the detailed result to check warnings. |
| `gemini_request` / `gemini_request_detailed` | Use `contents` for Gemini and Gemma generation, and `content` for [Google embeddings](multimodal.md#short-text-windows). Generation supports `systemInstruction`, `functionCall`/`functionResponse`, `tools`, `generationConfig.responseSchema`, and [inline media](studies/gemini-media.md) (images, PDFs, audio, timed clips) | Estimate. The Google SDK fixtures and [hosted usage](live-verification.md#examples-from-real-recordings) measure different things. Check the [endpoint comparison](studies/gemini-media.md#why-a-total-can-still-differ) before interpreting a difference. |

The Gemini adapter counts selected strings from tool declarations, calls and results. `gemini_tool_framing_not_counted` flags missing server formatting. For typed schemas it follows the [local SDK traversal](https://github.com/googleapis/python-genai/blob/d4c3c9efa278a0022392baf8386b0a0e4dec5125/google/genai/local_tokenizer.py#L134-L206) for common fields. Tocolo also traverses `parametersJsonSchema`, `responseJsonSchema` and the [text schema](https://aistudio.google.com/api-reference/generate-content) in `generationConfig.responseFormat`, including the [SDK list form](https://github.com/googleapis/python-genai/blob/d4c3c9efa278a0022392baf8386b0a0e4dec5125/google/genai/models.py#L2292-L2297). `gemini_response_schema_estimate` flags schema accounting that can differ from hosted usage. The detailed adapter warns when it omits `toolConfig` or managed tools such as Google Search.

For direct OpenAI requests, preserve the original endpoint, model identifier and request shape. Adjacent text parts can share a token. A Chat assistant refusal contributes text. An audio ID refers to remote state which the adapter cannot fetch. Future hosted tool runs can add substantial usage beyond the local estimate.

Use the original provider request when you have it. In particular, converting to canonical form can discard document boundaries, parallel reply IDs and citation controls. For OpenAI Responses PDFs, pass `input_file.detail` in the native payload. Explicit low or high detail cannot be represented by a canonical PDF. Rust callers constructing `ResponsesPart::InputFile` literals must include `detail: Detail::Auto` for the default. JSON callers can omit it.

When replicating an Anthropic SDK call, include a local `betas` list if the actual call sets that header. See [the measured thinking flag](studies/claude-tool-history.md#thinking). For LFM or Ergo templates, use `reasoning_content` for the assistant trace on both sides of the comparison. The Chat adapter treats `reasoning` as an alias for `reasoning_content`. It rejects a non-null message-level `thinking` field because some checkpoints render it and others ignore it. This restriction does not apply to a top-level thinking option or the Anthropic Messages adapter. If the spelling or a custom template matters, count the fully rendered string with the checkpoint tokenizer.

For Claude, use the original Messages payload with a top-level `system` field. Supply the full history locally. A [stored conversation](https://platform.claude.com/docs/en/build-with-claude/message-threads) can reference earlier input the counter cannot see. Tocolo accepts thread creation and rejects continuations and [deferred tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool). An explicit cache marker on an empty text or thinking block is invalid.

The Anthropic adapter accepts client tools with an omitted type or `"type":"custom"`. Estimates include one [tool system prompt](https://platform.claude.com/docs/en/about-claude/pricing#tool-use) per nonempty tool list. For [forced tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools), count the original Messages payload. Canonical requests assume automatic tool choice and omit tool input examples. A model missing from the published table uses a 313-token estimate and reports `anthropic_tool_prompt_unpublished`. The remaining schema and turn costs are estimates. For [server tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool) and [MCP servers](https://platform.claude.com/docs/en/agents-and-tools/mcp-connector), the provider controls part of the input. Tocolo rejects those declarations to avoid understating the request. Use recorded provider usage for these requests.

A call can incur different framing costs depending on the following reply. [Claude tool history](studies/claude-tool-history.md) describes the measured serial calls, parallel invocations and attachments. For prior thinking, a tool result continues a turn. A fresh user prompt may instead cause the service to discard old reasoning. Keep the original roles, IDs and part boundaries.

For [tool input examples](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#providing-tool-use-examples), the Messages adapter counts each nonempty `input_examples` array as compact JSON and reports `anthropic_tool_examples_format_estimated`. Anthropic’s internal formatting can add tokens. When comparing against another provider, the CLI reports `anthropic_tool_examples_not_counted` because the canonical request omits these examples.

The CLI accepts JSON on stdin or `--file` with `chat MODEL`, `responses MODEL`, `request MODEL`, `profile MODEL` (auto-detects canonical, OpenAI Chat or Responses, Anthropic Messages, Gemini, and single-string embedding JSON), `trim-request MODEL`, `anthropic-messages MODEL`, and `gemini-request MODEL`, plus `info MODEL`, `fits MODEL`, `truncate MODEL`, `chunk MODEL`, `estimate MODEL` (`--min-strata`, `--max-strata`, `--max-sample-fraction`), `token-spans MODEL`, `compare MODELS`, `batch-jsonl MODEL FILE` (`--override-model`, `--continue-on-error`), `cost MODEL --input N --output M` (or `--file usage.json --batch`), and `.gitignore`-aware parallel directory counting via `count-dir MODEL DIR` (`--exclude`, `--sampled`). Pass `-q`/`--raw` for bare scalar output in shell scripts, and configure the artifact cache via `--cache`, `TOCOLO_CACHE`, or the default OS cache directory.

Use `Counter::profile_request(&Request, Option<&PriceSheet>)` for per-section token and optional input-cost attribution (`system`, each message, each tool definition, `response_format`, and residual `framing`, plus `top_contributors`), `Counter::token_spans(text)` for exact UTF-8 byte ranges per token on BPE/Metaspace/SentencePiece backends, `compare_text` / `compare_request` (and `CounterPool::compare_*`) for side-by-side multi-model cost and context routing, and `count_requests_batch` / `trim_requests_batch` for parallel batch processing.

## Native C, C++17, Swift, Ruby & Go bindings

All native language bindings link against the unified `tocolo_v2_*` C ABI ([bindings/include/tocolo.h](../bindings/include/tocolo.h)) built with `cargo build --release --locked --features ffi,parallel --lib`:

- **C++17**: Header-only RAII wrapper at [bindings/cpp/tocolo.hpp](../bindings/cpp/tocolo.hpp) (`tocolo::Counter`, `StreamCounter`, `CounterPool`).
- **Swift**: SwiftPM package at [bindings/swift/Package.swift](../bindings/swift/Package.swift) (`Counter`, `StreamCounter`, `CounterPool`).
- **Ruby**: Ruby wrapper using the `fiddle` gem at [bindings/ruby/lib/tocolo.rb](../bindings/ruby/lib/tocolo.rb) (`Tocolo::Counter.open`, `StreamCounter`, `CounterPool`, `compare_text`).
- **Go**: Idiomatic cgo module at [bindings/go/tocolo.go](../bindings/go/tocolo.go) (`example.com/tocolo/bindings/go/v2`: `tocolo.Open`, `Counter`, `StreamCounter`, `CounterPool`).

## Budgeting and pricing

`check_context(input_tokens, reserved_output)` checks known input, output and combined limits. The result reports each overflow and remaining combined capacity. An unknown combined window gives `fits: null` unless a known limit already fails. A caller-supplied limits object replaces the model snapshot. For embeddings, pass the raw text count to this check. For a complete input, use `profile_request(...).context` or, in Rust, `request_limits().check(total, 0)`. For chat, include framing and content in the input count.

### Raw text and chunking

`fits`, `truncate`, `chunks` and `chunk_with` use the same raw-text method as the counter. On byte-bounded encodings a byte length within the budget proves that the text fits immediately. Otherwise the counter can examine a prefix or count the full input.

`truncate` preserves a fitting string unchanged. When the input exceeds the budget it returns a fitting UTF-8 prefix. It may stop before the longest one because adding a character can reduce the count. For example, GPT-4o counts `cach` as two tokens and `cache` as one.

`chunk_with` supports overlap and `ChunkBoundary::{Token, Line, Paragraph, Sentence}` and returns `text`, `start_byte`, `end_byte` and `tokens` per chunk. Overlap is a target. When repeating text would fill the whole budget, the next chunk starts at the previous end so each chunk covers new bytes.

`token_spans` returns half-open ranges in the original UTF-8 **bytes**. A token may cover part of a character. In a custom Hugging Face tokenizer, an added token can absorb whitespace where another token starts. Their byte ranges then overlap. In Rust use `&text.as_bytes()[range]` for those bytes. Use `chunks` for valid text boundaries. A backend that cannot map tokens to the original input, for example after an NFC rewrite, can return `Error::Unsupported` even when it can count the string.

To control how the tokenizer treats literals such as `<|endoftext|>`, call `text_with_special` with `SpecialTokens::Default`, `OrdinaryOnly` or `AllowAll`. A backend without registered special tokens can reject `AllowAll`.

### Sampling and context limits

`estimate_sampled(text, options)` and `estimate_file_sampled(path, options)` sample windows with surrounding context. The file method supports random access. The byte budget covers the sampled windows. Reading surrounding context, scanning frame padding and falling back to a full count can require more bytes.

WordPiece can encode an entire long word as one unknown token even if a fragment costs dozens. At a long word boundary the sampler looks for the rest of the word and credits only the overlapping part. The extra context is bounded by the tokenizer's word length limit, with additional room for decomposed Hangul when the tokenizer applies NFC. Normalization, added tokens and unusually long runs can still affect these estimates.

For effective inputs up to 1 MiB, a zero estimate triggers a full count. The same applies when the windows average at most one observed token, the interval includes zero and relative uncertainty reaches 100%. This catches short islands of text among whitespace. Larger inputs can still have a zero estimate despite containing tokens. Check `exact_fallback` to see whether the counter processed the entire input. Even a full pass on an estimated model retains estimate quality.

`lower_bound_95` and `upper_bound_95` describe a nominal sampling interval. Repetition or a dense attachment can make the observed error larger than the target. Sampling cannot measure the gap between a local estimate and a hosted provider.

Treat `max_relative_error` as a stopping target. In a local check of ten counters on 24 mixed-language, code and data files, 39 of 240 default samples were within 0.2% of the full local count. Setting `max_relative_error = 0.002` moved that to 40 of 240. Every run at that setting exhausted its sample budget before reaching the requested half-width. If a difference that small matters, use the full counter.

For documents with short bursts of code or dense data, try more locations with shorter windows. This keeps the same initial 32 KiB sampling budget and the same 1 MiB maximum as the defaults. More windows require more surrounding context and file reads. Compare the results against full counts on representative inputs.

```rust
let options = tocolo::SampleOptions {
    min_strata: 64,
    window_bytes: 512,
    max_strata: 2048,
    ..Default::default()
};
```

- For a strict budget, use `check_context_sampled`. It needs a proven bound or the full local count. Inspect `context.fits` and `provisional` before admitting a request.
- For a statistical decision, opt into `check_context_sampled_provisional` or the CLI's `count-dir --sampled --budget N --provisional-budget`.

### Streaming and remote context

Pass text deltas to `counter.stream()` after parsing the transport protocol. Use `push` for a running count, or `feed` to defer work until `tokens()`, `snapshot()` or `finish()`. Use `push_bytes` or `feed_bytes` when UTF-8 characters can span frames. Rust also exposes `stream_owned()`, `reset()` and `estimate_cost_with_input()`.

Streaming discards completed prefixes where the tokenizer can split safely. A long sequence without a usable boundary can stay in memory. Asking for a count on every small update can then take quadratic total work. For such inputs, prefer `feed` and query the count at intervals.

For OpenAI Responses with `previous_response_id`, `conversation` or `prompt`, supply the known remote token count with `openai_responses_with_prior` (`--prior-tokens`). For Gemini `cachedContent` use `gemini_request_detailed_with_cached` (`--cached-tokens`). Tocolo cannot fetch remote history.

### Batching and prices

`BatchPlanner` accepts per-item token counts, a token cap, an item cap, and fixed per-batch overhead—plus `plan_with_costs` (`plan_batch_with_costs` in Python, `planBatchWithCosts` in Node, `planBatchWithCostsJson` in WASM) for an optional per-batch cost cap in trillionths of a dollar.

Rates are integer microdollars per million tokens. Start with `PriceSheet::bundled()` or `PriceSheet::empty(source)`. Add individual overrides with `with_model()` or combine sheets with `merge()`. Use `PriceSheet::from_json()` for external rates.

Keep usage fields disjoint. Set `batch: true` to apply explicit batch rates or a discount in basis points. A discount rounds each line down to a trillionth of a dollar. For a long-context threshold or multiple `ContextTier` entries, each field uses the highest crossed threshold that sets it. An absent required price returns an error.

A Rust `CostEstimate` includes the source string, the selected tier, itemized `trillionths_usd` and an exact decimal `total_usd`. Use `total_trillionths()` for the integer total. The JSON field is `total_trillionths_usd`. Deserialization rejects malformed or overflowing integer totals. For a manually edited struct use `checked_total_trillionths()`.

Anthropic `cache_control` marks a prefix eligible for caching. `anthropic_messages_detailed` reports its size as `cached_input_tokens`. The CLI uses ordinary input pricing for that prefix in both `profile` and `batch-jsonl`. The batch report also shows `cacheable_input_tokens`. Actual cache reads can cost less and writes can cost more. To model a known hit, set `CompareOptions.cache_read_tokens` or provide disjoint `Usage` to `Counter::estimate_cost`.

Claude [adds system instructions for structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs). Tocolo adds the [estimated instruction cost](studies/claude-tool-history.md#structured-output) once for a supported JSON schema and reports `anthropic_structured_output_instructions_estimated`. It places the estimate and visible schema after the supplied system blocks and before the messages. A [cache breakpoint](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) on the final text message includes that schema, as does automatic caching for the same prompt. The provider's extra wording and its position among system blocks remain uncertain.

For model comparisons and `batch-jsonl`, missing audio or cache-read rates fall back to the ordinary input rate. Both paths use `CompareOptions::estimate_cost` and preserve billable units when picking a price tier. The context total includes the audio context tokens. For GPT-6.3 Astra, 600 audio context tokens contribute 1,200 billable input units. Use `Counter::estimate_cost` on disjoint, already billable usage to require an explicit price for every category.

```python
from tocolo import Counter

sheet = {"source": "my contract", "models": {
    "gpt-4o": {"input": 2_500_000, "cache_read": 1_250_000}
}}
with Counter("gpt-4o") as model:
    result = model.cost({"input": 800, "cache_read": 200}, prices=sheet)
    assert result["total_usd"] == "0.002250000000"
```

The bundled sheet records the models.dev snapshot digest. [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) and [Meta Muse Ember 1.1 and Spark 1.3](https://dev.meta.ai/docs/pricing-rate-limits) use provider rate cards. Check the specific model's limits separately. A missing rate or limit means the catalog has no reviewed value. [Prices](../data/pricing.json) · [Limits](../data/models.json)

When a price sheet contains separate rates for a base model and a specific alias or dated ID, open the counter with the ID you pay for. Its explicit rate wins. Comparison results keep the canonical ID in `model` and include `requested_model` when the supplied ID differs. This lets you tell two routes apart after sorting by cost.

### Local tariffs and currency conversion

The existing `cost` operation and bundled prices use USD. Choose `currency_cost` when you have a local tariff or a dated exchange rate. Both modes apply the same context thresholds, batch rules, and usage categories. Rates never come from a network call. Currency codes must contain three uppercase ASCII letters. Callers are responsible for checking the actual currency and effective date.

A direct tariff uses **millionths of a currency unit per million tokens**. For example, an illustrative rate of 1,250 KRW per million input tokens becomes the integer 1,250,000,000. This is a synthetic example. It makes no claim about the price of A.X-K2. For a per-thousand tariff, multiply by 1,000 to get the price per million before scaling. Missing local rates fail.

```python
from tocolo import Counter, CurrencyCost

pricing = {
    "kind": "local",
    "currency": "KRW",
    "prices": {
        "source": "illustrative tariff",
        "models": {"skt/A.X-K2": {"input": 1_250_000_000}},
    },
}
with Counter("skt/A.X-K2") as model:
    fee: CurrencyCost = model.currency_cost({"input": 1000}, pricing)
    assert fee["total"] == "1.250000000000"
    assert fee["currency"] == "KRW"
```

For conversion, provide a positive rational number of target units per USD. Omit `prices` for the bundled USD snapshot or pass a USD contract. The illustrative quote below values one dollar at 0.91 EUR.

```json
{
  "kind": "convert_usd",
  "currency": "EUR",
  "rate": {"numerator": 91, "denominator": 100, "source": "example only"}
}
```

A `currency_cost` request takes a `usage` object and either of these objects as `pricing`. For the CLI, save the pricing object as `pricing.json` and run `tocolo cost gpt-4o --input 1000 --currency-pricing pricing.json` with the matching model ID. The Rust equivalents are `CurrencyPricing::estimate(id, &usage)` and `counter.currency_cost(&usage, &pricing)`. Node uses `currencyCost(usage, pricing)`, Ruby uses `currency_cost(usage, pricing)`, and WASM uses `currencyCostJson(usageJson, pricingJson)`. Other bindings accept the operation through their JSON interface.

The result retains the table source, tier and any exchange ratio. Each converted line rounds to the nearest trillionth, ties to even. The total sums the rounded lines. Keep the decimal strings or use a decimal library until presentation. Choose locale, minor units and invoice rounding in the application. Existing streaming, profiling and comparison fields named `*_usd` remain USD. No conversion, default provider, tax or settlement policy is inferred from a model name or system locale.

## Media

For audio, inspect `model_info(id)["capabilities"]["audio"]` in Python. Each supported direction (`input` or `output`) reports its rule, unit and, when fixed, `required_sample_rate` in Hz. Pass PCM frames per channel at the actual rate. An absent rate means the rule accepts a range of rates. To estimate a resampled clip, pass `allow_resample=True` to Python’s `audio` or call `Counter::audio_resampled` in Rust. The result can describe encoder positions, placeholder tokens or generated codec frames. Only combine quantities that share the same context budget.

Read the `unit` alongside the numeric count. `tokens`, `audio_tokens`, `encoder_positions`, `codec_frames` and `placeholders` describe different quantities. In Rust, `model_info(id)` returns the canonical model and capabilities for the requested ID. Use those capabilities or `Counter::capabilities()` to inspect operations, units and processor metadata. Calling `Model::capabilities()` on the canonical model loses any downgrade for an unrecognized dated snapshot.

MP3 files without a usable frame count use a bounded duration estimate. After skipping ID3 tags, the reader walks consecutive frames for clips up to 1 MiB. For larger clips it reads at most 128 KiB across a 32 KiB prefix and 32 equally spaced regions. Abrupt bitrate changes can still cause errors. When available, pass the measured frame count and sample rate directly.

Use `audio_bytes` or `audio_file` to read sample counts from WAV, FLAC, Ogg Opus and MP3. Resampling is opt-in via `allow_resample`. [Gemini generation inputs](studies/gemini-media.md#build-a-request) with the tiled or resolution processor also accept uncompressed AIFF and single-stream Ogg Vorbis. `wav_bytes` and `wav_file` accept WAV only.

For images, use `image_bytes` or `image_file`. Check `scanned_warning` from `pdf_bytes` or `pdf_file` for pages without selectable text or fonts without usable character mappings. Even with a text layer, [OpenAI PDF estimates](studies/openai-requests.md#pdf-uncertainty) can differ substantially from hosted usage. Read the warnings on the detailed request before enforcing a hard cutoff. For video, provide the duration and frame rate to `video`. These operations run locally without decoding pixels or PCM samples.

### Embedding items

Give each embedding item one user message. Tocolo counts the supplied content, [automatic markers](multimodal.md#short-text-windows) for supported text checkpoints, and the default processor framing for OpenEmbed and Qwen3-VL embeddings. Use `profile_request` to check the full input length before truncation. The Gemini adapter accepts singular `content` for embedding requests. [Examples, input limits and processor assumptions](multimodal.md)

For `batch-jsonl`, each embedding `input` string uses the same framing as `profile`. Explicit token ID arrays count as supplied. Use a `text` row to count raw content. Without `--max-tokens`, `trim-request` respects both the processed input cap and the context left after `--reserved-output`. An explicit budget overrides the default.

### Choosing a video rule

Check `model_info(id)["capabilities"].get("video")` in Python or `counter.capabilities().video` in Rust for a dedicated provider rule. When the field is absent, most vision-capable generation models can estimate independent frames from dimensions and FPS. [Kanana 2 O](multimodal.md#kanana-2-o) rejects video, and embedding models require a dedicated video rule. An independent-frame estimate cannot establish whether the provider accepts a native video or how it compresses frames.

[Amazon Nova Lite and Pro v1](https://docs.aws.amazon.com/nova/latest/userguide/modalities-video.html) resize frames independently of the source resolution. Use `c.video(30_000)` for 30 seconds. Tocolo rounds a partial second up, budgets 288 tokens per sampled second and caps the estimate at 960 frames (276,480 tokens). Omit FPS and use automatic detail because the provider controls sampling.

[Nova 2 Lite](https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.html) uses the same examples through 16 minutes. For longer clips AWS describes a cap but lists increasing frame counts in the same guide. Tocolo returns an unsupported error beyond 16 minutes. For a standalone image, the API reports a flat 230 input tokens. This is a billing count, and the internal visual representation can vary with image size.

### GPT-6.3 Astra video reads

The [Responses video tool](https://developers.openai.com/api/docs/guides/tools-video-understanding) lets the model select segments and return to them. Budget each read using the requested frame rate, the duration up to the exclusive end time and the frame dimensions **after** cropping and resizing. For a silent read, omit audio.

```python
from tocolo import Counter

with Counter("gpt-6.3-astra") as c:
    images = c.video(2000, fps=2, width=768, height=432, detail="original")
    audio = c.audio(96000, 48000, "input")
    media_context = images["tokens"] + audio["tokens"]
    quote = c.cost({"input": images["tokens"], "input_audio": 2 * audio["tokens"]})
    assert media_context == 1636
    assert quote["total_usd"] == "0.013248000000"
```

This reproduces the published example at uncached Standard rates before interframe compression. Four frames use about 1,616 image tokens and the clip uses about 20 audio context tokens. The [audio rule](https://developers.openai.com/api/docs/guides/audio-understanding) bills about twice the audio context count. Raw `Usage.input_audio` accepts billable units. Use `Counter::billable_audio_input` in Rust. Request profiling and comparisons apply the multiplier automatically. Include the rest of the prompt when determining the pricing tier.

For a completed client read, pass a Responses `video_read_call_output` with increasing `timestamp_seconds`, inline frame data URLs and optional inline WAV audio. A failed read can supply a text explanation. For a continuation with `previous_response_id`, supply the known prior count. Returned frames appear in `breakdown.images`, and `breakdown.audio` measures context. A bare `input_video_reference` or remote file cannot tell an offline counter which segments will be read. Tocolo neither opens video containers nor reproduces interframe compression. M4A decoding and full stateless video transcript replay are outside this adapter.

Astra text uses a labeled `o200k_base` proxy. Strict text mode rejects this model. The video example checks one image size. Images use the 6-series patch grid. For [Responses PDFs](multimodal.md#openai-documents), automatic detail follows the measured high-detail path. See the [native preflight comparison](studies/direct-preflights.md) before using a count close to the model's limit.

## WebAssembly

Build from the checkout with the wasm32 standard library and the wasm-bindgen CLI version matching Cargo.lock.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version =0.2.130
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
wasm-bindgen target/wasm32-unknown-unknown/wasm-release/tocolo.wasm --target web --out-dir dist/wasm
```

```js
import init, { Counter } from "./dist/wasm/tocolo.js";
await init();
const counter = new Counter("gpt-4o", true);
try {
  console.log(counter.textTokens("hello world")); // 2n
} finally {
  counter.free();
}
```

`Counter.fromArtifact(id, bytes, exact)` accepts a `Uint8Array` from application storage (verifying the pinned SHA-256), and `Counter.fromTokenizer(name, format, bytes, pattern?)` loads arbitrary local tokenizers (`hf_json`, `tiktoken`, `tekken`, `sentencepiece`). The WASM module also exposes `installOpenAiTable(name, bytes)` (`wasm-slim` only), `modelsJson()`, `modelInfoJson(id)`, `artifactsJson()`, `compareTextJson()`, `compareRequestJson()`, `stream()` (`StreamCounter`: `push`, `feed`, `pushBytes`, `feedBytes`, `reset`, `tokens`, `totalBytes`, `chunkCount`, `statsJson`, `costJson`, `costWithInputJson`, `finishJson`), `recountJson`, `textTokens`, `textTokensWithSpecial`, `quality`, `method`, `textJson`, `textWithSpecialJson`, `infoJson`, `textBatchJson`, `textBatchPacked`, `tokenSpansJson`, `tokenSpansU32`, `estimateSampledJson`, `checkContextSampledJson`, `fits`, `truncate`, `truncateByteLen`, `chunksJson`, `chunksEndsU32`, `chunkWithJson`, `checkContextJson`, `costJson`, `currencyCostJson`, `planBatchJson`, `planBatchWithCostsJson`, `imageJson`, `imageBytesJson`, `audioJson`, `audioBytesJson`, `wavBytesJson`, `pdfBytesJson` (`pdf` feature only), `videoJson`, `chatJson`, `chatDetailedJson`, `openaiResponsesJson`, `anthropicMessagesJson`, `anthropicMessagesDetailedJson`, `geminiRequestJson`, `geminiRequestDetailedJson`, `userMessageJson`, `rerankPairJson`, `speechRequestJson`, `requestJson`, `profileRequestJson`, `trimRequestJson`, `countRequestsBatchJson`, and `trimRequestsBatchJson`. Run `python3 scripts/package_wasm.py` (or `--slim`) to create a distributable browser npm archive with the JavaScript loader, WebAssembly binary, TypeScript declarations and license notices.

## Cargo features

Default features are `fs`, `media` (`image`, `pdf`, `wav`), `portable-spm`, `bundled-openai` and `simd`. The SIMD scanners have portable fallbacks. The default Rust engines handle the catalog’s pinned `tokenizer.json` files without CMake or C++. For a minimal text-only or no-filesystem deployment, use `default-features = false` and enable only the features you need. `parallel` enables `rayon` multi-threading for `text_batch`, request batches, `compare_*`, and core-adaptive intra-document parallelism. `cli` and `ffi` enable the command-line tool and unified `tocolo_v2_*` C ABI respectively. `wasm` and `wasm-slim` enable pure-Rust WebAssembly bindings without filesystem dependencies (`wasm-slim` omits bundled OpenAI tables for a smaller `.wasm` binary). Optional `hf-tokenizers` and `native-spm` remain available for differential reference verification.
