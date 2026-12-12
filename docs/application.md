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

The example below requires the pinned Ergo tokenizer. With the CLI installed, run `lexcount --cache ./tokenizers cache install Amazon-FMR/Ergo` once on a connected machine or import a previously prepared cache bundle. The counter itself never downloads missing files.

```python
from lexcount import CounterPool

with CounterPool("./tokenizers") as pool:
    with pool.open("Amazon-FMR/Ergo", exact_text=True) as ergo:
        print(ergo.text_batch(["hello", "hello again"]))
```

`text_batch` returns integers in input order (and automatically parallelizes large batches when compiled with `--features parallel`). Call `text` for the method and quality of that counter. Single text, raw batch and media buffers preserve embedded NULs. Other models and supported inputs can be discovered with `models()` or `model_info(id)` in Python and Rust and `models()` or `modelInfo(id)` in Node. Lookup supports exact catalog IDs, case-insensitive matches, gateway/provider prefixes (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`, rejecting mismatched providers such as `anthropic/gpt-4o`), and unrecognized dated snapshots (`-YYYY-MM-DD` / `-YYYYMMDD`), which fall back to the base model with `quality: "estimate"` and a `snapshot_alias:` method prefix. For unlisted or private fine-tunes, load a local Hugging Face `tokenizer.json`, `.tiktoken`, `tekken.json`, or SentencePiece `.model` directly via `Counter::from_tokenizer_bytes` / `from_tokenizer_file` (Rust), `Counter.from_tokenizer_bytes` / `from_tokenizer_file` (Python), `Counter.fromTokenizerBytes` / `fromTokenizerFile` (Node), or `Counter.fromTokenizer` (WASM).

With the optional `parallel` feature, eligible BPE and Claude inputs from 64 to 128 KiB can split at safe boundaries. When multiple callers compete for Rayon workers, excess medium inputs can run serially on their calling threads. Benchmark concurrency and single-call latency separately. Limit application concurrency directly if total CPU consumption matters.

## Edited documents

Use `counter.recount(current_text)` for successive versions of a document. It returns the same count, quality, method and unit as `counter.text(current_text)`. Supply the full current text, including line endings. Use a separate counter for each editor or tenant. An empty revision releases the previous document. [Methods by language](bindings.md)

```rust
let counter = lexcount::Counter::new("gpt-4o", Default::default())?;
let draft = "A paragraph of text.\n".repeat(1_000);
let before = counter.recount(&draft)?;
let revised = draft.replacen("paragraph", "section", 1);
let after = counter.recount(&revised)?;
assert_eq!(after, counter.text(&revised)?);
counter.recount("")?;
```

The first call builds a local index. Recount scans unchanged bytes and tokenizes only the changed region between safe boundaries. The current implementation retains one eligible UTF-8 document from 4 KiB through 4 MiB. Shorter or larger inputs and inputs without usable boundaries go through ordinary counting. Raw input storage belongs to the handle, never to the pool. Use ordinary `text` for sensitive inputs that should not persist. A recalculation cannot upgrade an estimated model to exact. The [Qwen Max study](studies/qwen-recount.md) shows how edits can move tokenizer boundaries even in unchanged text.

For the CLI pass a JSON array of successive revisions to `lexcount text-batch gpt-4o --recount`. For JSON clients use `{"op":"recount","text":"full revision"}` on the same counter. A single CLI invocation shares the index across the array. Use streaming for append-only byte chunks, and the structured request methods for provider templates, tools and media.

## Choosing a counting path

Use a full pass for individual prompts, billing comparisons and decisions near a context limit. Set `exact_text` to reject routes without a verified local text tokenizer. Always inspect the result's quality and unit. `Exact` covers the specified tokenizer operation, `Formula` uses a documented rule, and `Estimate` can include an inferred tokenizer or template. A full count on a hosted model can still be an estimate. Counting a structured request can also have a different quality from counting its raw text.

If you only need a yes/no budget decision, `fits` can stop early. For incrementally arriving text, use a stream counter so tokens crossing fragment boundaries are accounted for. For large documents, [sampling](#sampling-and-context-limits) trades accuracy for less work.

For a recurring workload on an estimated route, `Counter::calibrated_text` and `Counter::calibrated_user_message` apply a scale bound to the model and method. Fit raw text and complete requests separately with `scripts/calibrate.py` from the repository. Evaluate on separate examples from the same workload and check undercounts as well as average error. Calibration remains an estimate.

### Bring your own tokenizer

Use `Counter::from_tokenizer_file` or `Counter::from_tokenizer_bytes` for a private or newly released tokenizer. Choose `CustomFormat::HuggingFaceJson`, `Tiktoken { pattern }`, `Tekken` or `SentencePiece` and enable the corresponding backend. Pin the file digest and verify edge cases against the originating implementation. For tiktoken, supply the matching pre-tokenization regex. A custom counter describes that local text tokenizer only. Provide context limits and pricing separately, and validate any chat or media formatting in the application. For a catalog entry, `Counter::from_artifact_bytes` checks the registered digest.

## Structured requests

Use `Counter::count_request(&Request)` for a canonical, provider-agnostic request (`system`, multi-turn `messages`, `tools`, `response_format`, and inline image/audio/PDF/video parts) returning a `RequestCount` with an itemized `breakdown` (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`) plus top-level `cached_input_tokens` and `warnings`. Provider-native adapters accept real API JSON payloads (ignoring non-token-affecting sampling fields such as `temperature`, `top_p`, `stream`, `seed`, and `max_tokens`):

| Adapter | Scope | Result |
| --- | --- | --- |
| `chat` / `chat_detailed` | All OpenAI chat models (`gpt-4o*`, `gpt-4.1*`, `gpt-5*`, `gpt-6*`, `o1`/`o3`/`o4-mini`), Amazon Ergo, and open-weight chat families (Qwen/ChatML, DeepSeek, GLM, Mistral Tekken, Kimi, Gemma 4, LiquidAI LFM). Supports `system`/`developer`/`user`/`assistant`/`tool` roles, `tool_calls`, nested JSON Schema tools, `response_format`, and inline base64 images and audio (`wav`/`mp3`/`flac`/`ogg`/`opus`) | Exact on pinned Ergo checkpoints without tools/media; estimate elsewhere. Preserves exact OpenAI Cookbook totals (124, 101) and 24/24 Ergo fixtures |
| `openai_responses` | OpenAI Responses API (`instructions`, string or item-list `input`, `function_call`/`function_call_output`, `tools`, `text.format`, inline images/files) | Uses measured single-user framing for plain-text inputs where available; estimate for multi-item/tool payloads |
| `anthropic_messages` / `anthropic_messages_detailed` | All 20 Claude models (18 with measured single-user profiles): single-user, arbitrary multi-turn conversations, `system` (string or blocks), `tools`, `tool_use`/`tool_result`, `thinking`, base64 `image` and `document` (PDF) blocks | Estimates matched 14 archived requests and five of six independent [holdout requests](../verification/ISSUES.md). The Haiku 4.5 assistant-prefill case ran three tokens high. |
| `gemini_request` / `gemini_request_detailed` | All Google Gemini and Gemma models: `contents`, `systemInstruction`, `functionCall`/`functionResponse`, `tools`, `generationConfig.responseSchema`, and `inlineData` (images, PDFs, WAVs) | Estimate; matches 15/15 Google SDK fixtures across 16 Gemma-3-backed routes |

The CLI accepts JSON on stdin or `--file` with `chat MODEL`, `responses MODEL`, `request MODEL`, `profile MODEL` (auto-detecting canonical, OpenAI Chat, Anthropic Messages, or Gemini JSON), `trim-request MODEL`, `anthropic-messages MODEL`, and `gemini-request MODEL`, plus `info MODEL`, `fits MODEL`, `truncate MODEL`, `chunk MODEL`, `estimate MODEL` (`--min-strata`, `--max-strata`, `--max-sample-fraction`), `token-spans MODEL`, `compare MODELS`, `batch-jsonl MODEL FILE` (`--override-model`, `--continue-on-error`), `cost MODEL --input N --output M` (or `--file usage.json --batch`), and `.gitignore`-aware parallel directory counting via `count-dir MODEL DIR` (`--exclude`, `--sampled`). Pass `-q`/`--raw` for bare scalar output in shell scripts, and configure the artifact cache via `--cache`, `LEXCOUNT_CACHE`, or the default OS cache directory.

Use `Counter::profile_request(&Request, Option<&PriceSheet>)` for per-section token and optional input-cost attribution (`system`, each message, each tool definition, `response_format`, and residual `framing`, plus `top_contributors`), `Counter::token_spans(text)` for exact UTF-8 byte ranges per token on BPE/Metaspace/SentencePiece backends, `compare_text` / `compare_request` (and `CounterPool::compare_*`) for side-by-side multi-model cost and context routing, and `count_requests_batch` / `trim_requests_batch` for parallel batch processing.

## Native C, C++17, Swift, Ruby & Go bindings

All native language bindings link against the unified `lexcount_v2_*` C ABI ([bindings/include/lexcount.h](../bindings/include/lexcount.h)) built with `cargo build --release --locked --features ffi,parallel --lib`:

- **C++17**: Header-only RAII wrapper at [bindings/cpp/lexcount.hpp](../bindings/cpp/lexcount.hpp) (`lexcount::Counter`, `StreamCounter`, `CounterPool`).
- **Swift**: SwiftPM package at [bindings/swift/Package.swift](../bindings/swift/Package.swift) (`Counter`, `StreamCounter`, `CounterPool`).
- **Ruby**: Ruby wrapper using the `fiddle` gem at [bindings/ruby/lib/lexcount.rb](../bindings/ruby/lib/lexcount.rb) (`Lexcount::Counter.open`, `StreamCounter`, `CounterPool`, `compare_text`).
- **Go**: Idiomatic cgo module at [bindings/go/lexcount.go](../bindings/go/lexcount.go) (`github.com/lexcount/lexcount/bindings/go/v2`: `lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`).

## Budgeting and pricing

`check_context(input_tokens, reserved_output)` checks known input, output and combined limits. The result reports each overflow and remaining combined capacity. An unknown combined window gives `fits: null` unless a known limit already fails. A caller-supplied limits object replaces the model snapshot. Supply the complete serialized request count when enforcing a request budget.

### Raw text and chunking

`fits`, `truncate`, `chunks` and `chunk_with` use the same raw-text method as the counter. On byte-bounded encodings a byte length within the budget proves that the text fits immediately. Otherwise the counter can examine a prefix or count the full input. A fitting string survives truncation unchanged. `chunk_with` supports overlap and `ChunkBoundary::{Token, Line, Paragraph, Sentence}` and returns `text`, `start_byte`, `end_byte` and `tokens` per chunk.

`token_spans` returns half-open ranges in the original UTF-8 **bytes**. A token may cover part of a character. In Rust use `&text.as_bytes()[range]` for those bytes. Use `chunks` for valid text boundaries. A backend that cannot map tokens to the original input, for example after an NFC rewrite, can return `Error::Unsupported` even when it can count the string.

To control how the tokenizer treats literals such as `<|endoftext|>`, call `text_with_special` with `SpecialTokens::Default`, `OrdinaryOnly` or `AllowAll`. A backend without registered special tokens can reject `AllowAll`.

### Sampling and context limits

`estimate_sampled(text, options)` and `estimate_file_sampled(path, options)` sample windows with surrounding context. The file method supports random access. A zero-token sample triggers a full count for effective inputs up to 1 MiB, which catches short islands of text among whitespace. Larger inputs can still have a zero estimate despite containing tokens. Check `exact_fallback` to see whether the counter processed the entire input. Even a full pass on an estimated model retains estimate quality.

`lower_bound_95` and `upper_bound_95` describe a nominal sampling interval. Repetition or a dense attachment can make the observed error larger than the target. Sampling cannot measure the gap between a local estimate and a hosted provider.

- For a strict budget, use `check_context_sampled`. It needs a proven bound or the full local count. Inspect `context.fits` and `provisional` before admitting a request.
- For a statistical decision, opt into `check_context_sampled_provisional` or the CLI's `count-dir --sampled --budget N --provisional-budget`.

### Streaming and remote context

Pass text deltas to `counter.stream()` after parsing the transport protocol. Use `push` for a running count, or `feed` to defer work until `tokens()`, `snapshot()` or `finish()`. Use `push_bytes` or `feed_bytes` when UTF-8 characters can span frames. Rust also exposes `stream_owned()`, `reset()` and `estimate_cost_with_input()`.

For OpenAI Responses with `previous_response_id`, `conversation` or `prompt`, supply the known remote token count with `openai_responses_with_prior` (`--prior-tokens`). For Gemini `cachedContent` use `gemini_request_detailed_with_cached` (`--cached-tokens`). Lexcount cannot fetch remote history.

### Batching and prices

`BatchPlanner` accepts per-item token counts, a token cap, an item cap, and fixed per-batch overhead—plus `plan_with_costs` (`plan_batch_with_costs` in Python, `planBatchWithCosts` in Node, `planBatchWithCostsJson` in WASM) for an optional per-batch cost cap in trillionths of a dollar.

Price-sheet rates are **integer microdollars per million tokens** (`Rates`). Usage fields are disjoint and support `batch: true` (selecting `batch_input`/`batch_output` or applying `batch_discount_bps`) as well as automatic `long_context_threshold` (`long_input`, `long_output`, `long_cache_read`, `long_cache_write`, `long_reasoning`) and multi-step `tiers: Vec<ContextTier>` (e.g., 32k / 128k / 256k curves). Use `PriceSheet::bundled()`, `PriceSheet::empty(source)`, `PriceSheet::from_json()`, `with_model()`, and `merge()` to customize or override rates at runtime. Each `CostEstimate` reports `source` (`Cow<'static, str>`), `tier` (`Cow<'static, str>`), per-category `trillionths_usd`, `total_trillionths_usd` (`total_trillionths() -> u128` in Rust), and an exact decimal `total_usd`; core output structs also derive `Deserialize` for round-trip JSON workflows.

```python
from lexcount import Counter

sheet = {"source": "my contract", "models": {
    "gpt-4o": {"input": 2_500_000, "cache_read": 1_250_000}
}}
with Counter("gpt-4o") as model:
    result = model.cost({"input": 800, "cache_read": 200}, prices=sheet)
    assert result["total_usd"] == "0.002250000000"
```

Limits and pricing come from direct provider/ID matches in the same models.dev snapshot used to build this catalog. The price sheet records the source file's SHA-256. A missing rate or limit means the catalog has no reviewed value. [Prices](../data/pricing.json) · [Limits](../data/models.json)

### Local tariffs and currency conversion

The existing `cost` operation and bundled prices use USD. Choose `currency_cost` when you have a local tariff or a dated exchange rate. Both modes apply the same context thresholds, batch rules, and usage categories. Rates never come from a network call. Currency codes must contain three uppercase ASCII letters. Callers are responsible for checking the actual currency and effective date.

A direct tariff uses **millionths of a currency unit per million tokens**. For example, an illustrative rate of 1,250 KRW per million input tokens becomes the integer 1,250,000,000. This is a synthetic example. It makes no claim about the price of A.X-K2. For a per-thousand tariff, multiply by 1,000 to get the price per million before scaling. Missing local rates fail.

```python
from lexcount import Counter, CurrencyCost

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

A `currency_cost` request takes a `usage` object and either of these objects as `pricing`. For the CLI, save the pricing object as `pricing.json` and run `lexcount cost gpt-4o --input 1000 --currency-pricing pricing.json` with the matching model ID. The Rust equivalents are `CurrencyPricing::estimate(id, &usage)` and `counter.currency_cost(&usage, &pricing)`. Node uses `currencyCost(usage, pricing)`, Ruby uses `currency_cost(usage, pricing)`, and WASM uses `currencyCostJson(usageJson, pricingJson)`. Other bindings accept the operation through their JSON interface.

The result retains the table source, tier and any exchange ratio. Each converted line rounds to the nearest trillionth, ties to even. The total sums the rounded lines. Keep the decimal strings or use a decimal library until presentation. Choose locale, minor units and invoice rounding in the application. Existing streaming, profiling and comparison fields named `*_usd` remain USD. No conversion, default provider, tax or settlement policy is inferred from a model name or system locale.

## Media

Read the `unit` alongside the numeric count. `tokens`, `audio_tokens`, `encoder_positions`, `codec_frames` and `placeholders` describe different quantities. In Rust, `model_info(id)` returns the canonical model and capabilities for the requested ID. Use those capabilities or `Counter::capabilities()` to inspect operations, units and processor metadata. Calling `Model::capabilities()` on the canonical model loses any downgrade for an unrecognized dated snapshot.

MP3 files without a usable frame count use a bounded duration estimate. After skipping ID3 tags, the reader walks consecutive frames for clips up to 1 MiB. For larger clips it reads at most 128 KiB across a 32 KiB prefix and 32 equally spaced regions. Abrupt bitrate changes can still cause errors. When available, pass the measured frame count and sample rate directly.

Image headers (`image_bytes` / `image_file`), PDFs (`pdf_bytes` / `pdf_file`, with `scanned_warning` when selectable text is empty), WAV files (`wav_bytes` / `wav_file`), compressed audio containers (`audio_bytes` / `audio_file` probing WAV, FLAC, OGG/Opus, and MP3 headers with opt-in `allow_resample`), and video duration/FPS estimation (`video`) all run locally without decoding pixels or PCM samples. Vision formulas also include `GeminiTiled`, `QwenVl28`, `QwenVl32`, `Llama4Vision`, and `Gemma4`; PDF rules include `Claude`, `Gemini25`, `GeminiEmbedding`, and `OpenAi`.

### Embedding items

Give each embedding item one user message. Lexcount omits chat framing, counts the supplied content, and reports the full length so you can check the input budget before sending the item. The Gemini adapter accepts singular `content` for embedding requests. [Examples, input limits and processor assumptions](multimodal.md)

### Choosing a video rule

Check `model_info(id)["capabilities"].get("video")` in Python or `counter.capabilities().video` in Rust for a dedicated provider rule. If that field is absent, a generation model with a vision rule can still estimate a sequence of independent images from dimensions and FPS. This fallback does not establish whether the provider accepts a native video or how it compresses frames.

[Amazon Nova Lite and Pro v1](https://docs.aws.amazon.com/nova/latest/userguide/modalities-video.html) resize frames independently of the source resolution. Use `c.video(30_000)` for 30 seconds. Lexcount rounds a partial second up, budgets 288 tokens per sampled second and caps the estimate at 960 frames (276,480 tokens). Omit FPS and use automatic detail because the provider controls sampling.

[Nova 2 Lite](https://docs.aws.amazon.com/nova/latest/nova2-userguide/using-multimodal-models.html) uses the same examples through 16 minutes. For longer clips AWS describes a cap but lists increasing frame counts in the same guide. Lexcount returns an unsupported error beyond 16 minutes. For a standalone image, the API reports a flat 230 input tokens. This is a billing count, and the internal visual representation can vary with image size.

### GPT-6.3 Astra video reads

The [Responses video tool](https://developers.openai.com/api/docs/guides/tools-video-understanding) lets the model select segments and return to them. Budget each read using the requested frame rate, the duration up to the exclusive end time and the frame dimensions **after** cropping and resizing. For a silent read, omit audio.

```python
from lexcount import Counter

with Counter("gpt-6.3-astra") as c:
    images = c.video(2000, fps=2, width=768, height=432, detail="original")
    audio = c.audio(96000, 48000, "input")
    media_context = images["tokens"] + audio["tokens"]
    quote = c.cost({"input": images["tokens"], "input_audio": 2 * audio["tokens"]})
    assert media_context == 1636
    assert quote["total_usd"] == "0.013248000000"
```

This reproduces the published example at uncached Standard rates before interframe compression. Four frames use about 1,616 image tokens and the clip uses about 20 audio context tokens. The [audio rule](https://developers.openai.com/api/docs/guides/audio-understanding) bills about twice the audio context count. Raw `Usage.input_audio` accepts billable units. Use `Counter::billable_audio_input` in Rust. Request profiling and comparisons apply the multiplier automatically. Include the rest of the prompt when determining the pricing tier.

For a completed client read, pass a Responses `video_read_call_output` with increasing `timestamp_seconds`, inline frame data URLs and optional inline WAV audio. A failed read can supply a text explanation. For a continuation with `previous_response_id`, supply the known prior count. Returned frames appear in `breakdown.images`, and `breakdown.audio` measures context. A bare `input_video_reference` or remote file cannot tell an offline counter which segments will be read. Lexcount neither opens video containers nor reproduces interframe compression. M4A decoding and full stateless video transcript replay are outside this adapter.

Astra text uses a labeled `o200k_base` proxy. Image and PDF estimates transfer the 6-series patch grid. The video example checks one image size, and strict text mode rejects this model.

## WebAssembly

Build from the checkout with the wasm32 standard library and the wasm-bindgen CLI version matching Cargo.lock.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.130
cargo build --locked --profile wasm-release --target wasm32-unknown-unknown --no-default-features --features wasm
wasm-bindgen target/wasm32-unknown-unknown/wasm-release/lexcount.wasm --target web --out-dir dist/wasm
```

```js
import init, { Counter } from "./wasm/lexcount.js";
await init();
const counter = new Counter("gpt-4o", true);
try {
  console.log(counter.textTokens("hello world")); // 2n
} finally {
  counter.free();
}
```

`Counter.fromArtifact(id, bytes, exact)` accepts a `Uint8Array` from application storage (verifying the pinned SHA-256), and `Counter.fromTokenizer(name, format, bytes, pattern?)` loads arbitrary local tokenizers (`hf_json`, `tiktoken`, `tekken`, `sentencepiece`). The WASM module also exposes `modelsJson()`, `modelInfoJson(id)`, `artifactsJson()`, `compareTextJson()`, `compareRequestJson()`, `stream()` (`StreamCounter`: `push`, `pushBytes`, `reset`, `tokens`, `totalBytes`, `chunkCount`, `statsJson`, `costJson`, `costWithInputJson`, `finishJson`), `textTokens`, `quality`, `method`, `textJson`, `textWithSpecialJson`, `infoJson`, `textBatchJson`, `tokenSpansJson`, `estimateSampledJson`, `checkContextSampledJson`, `fits`, `truncate`, `chunksJson`, `chunkWithJson`, `checkContextJson`, `costJson`, `planBatchJson`, `planBatchWithCostsJson`, `imageJson`, `imageBytesJson`, `audioJson`, `audioBytesJson`, `videoJson`, `chatJson`, `chatDetailedJson`, `openaiResponsesJson`, `anthropicMessagesJson`, `anthropicMessagesDetailedJson`, `geminiRequestJson`, `geminiRequestDetailedJson`, `userMessageJson`, `speechRequestJson`, `requestJson`, `profileRequestJson`, `trimRequestJson`, `countRequestsBatchJson`, and `trimRequestsBatchJson`. Run `python3 scripts/package_wasm.py` (or `--slim`) to create a distributable browser npm archive with the JavaScript loader, WebAssembly binary, TypeScript declarations and license notices.

## Cargo features

Default features are `fs`, `media` (`image`, `pdf`, `wav`), `portable-spm`, and `bundled-openai`. The default Rust engines handle the catalog’s pinned `tokenizer.json` files without CMake or C++. For a minimal text-only or no-filesystem deployment, use `default-features = false` and enable only the features you need. `parallel` enables `rayon` multi-threading for `text_batch`, request batches, `compare_*`, and core-adaptive intra-document parallelism. `cli` and `ffi` enable the command-line tool and unified `lexcount_v2_*` C ABI respectively. `wasm` and `wasm-slim` enable pure-Rust WebAssembly bindings without filesystem dependencies (`wasm-slim` omits bundled OpenAI tables for a smaller `.wasm` binary). Optional `hf-tokenizers` and `native-spm` remain available for differential reference verification.
