# Application integration

## Counter lifetime

Reuse a counter across calls. A pool deduplicates tokenizer engines for models that share the same digest, format, vocabulary and segmentation options (`CounterPool` uses an `RwLock` fast path and exposes `len()`, `is_empty()`, `preload()`, `evict()`, and `clear()` in Rust, mirrored via `lexcount_v2_pool_{len,preload,evict,clear}` across C, C++17, Python, Node/TS, Swift, Ruby, and Go). Pools belong to the application. Opening two pools with different cache directories isolates those caches. Failed opens can be retried after provisioning. Closing a pool releases its ownership of engines and existing counters keep working. A new pool observes changes to previously loaded files.

```python
from lexcount import CounterPool

with CounterPool("./tokenizers") as pool:
    with pool.open("Amazon-FMR/Ergo", exact_text=True) as ergo:
        print(ergo.text_batch(["hello", "hello again"]))
```

`text_batch` returns integers in input order (and automatically parallelizes large batches when compiled with `--features parallel`). Call `text` for the method and quality of that counter. Single text, raw batch and media buffers preserve embedded NULs. Other models and supported inputs can be discovered with `models()` or `model_info(id)` in Python and `models()` or `modelInfo(id)` in Node. Lookup supports exact catalog IDs, case-insensitive matches, gateway/provider prefixes (`openai/gpt-4o`, `openrouter/openai/gpt-4o`, `alibaba/Qwen3-8B`, rejecting mismatched providers such as `anthropic/gpt-4o`), and unrecognized dated snapshots (`-YYYY-MM-DD` / `-YYYYMMDD`), which fall back to the base model with `quality: "estimate"` and a `snapshot_alias:` method prefix. For unlisted or private fine-tunes, load a local Hugging Face `tokenizer.json`, `.tiktoken`, `tekken.json`, or SentencePiece `.model` directly via `Counter::from_tokenizer_bytes` / `from_tokenizer_file` (Rust), `Counter.from_tokenizer_bytes` / `from_tokenizer_file` (Python), `Counter.fromTokenizerBytes` / `fromTokenizerFile` (Node), or `Counter.fromTokenizer` (WASM).

## Structured requests

Use `Counter::count_request(&Request)` for a canonical, provider-agnostic request (`system`, multi-turn `messages`, `tools`, `response_format`, and inline image/audio/PDF/video parts) returning a `RequestCount` with an itemized `breakdown` (`text`, `framing`, `tools`, `response_format`, `images`, `audio`, `pdf`, `video`) plus top-level `cached_input_tokens` and `warnings`. Provider-native adapters accept real API JSON payloads (ignoring non-token-affecting sampling fields such as `temperature`, `top_p`, `stream`, `seed`, and `max_tokens`):

| Adapter | Scope | Result |
| --- | --- | --- |
| `chat` / `chat_detailed` | All OpenAI chat models (`gpt-4o*`, `gpt-4.1*`, `gpt-5*`, `gpt-6*`, `o1`/`o3`/`o4-mini`), Amazon Ergo, and open-weight chat families (Qwen/ChatML, DeepSeek, GLM, Mistral Tekken, Kimi, Gemma 4, LiquidAI LFM). Supports `system`/`developer`/`user`/`assistant`/`tool` roles, `tool_calls`, nested JSON Schema tools, `response_format`, and inline base64 images and audio (`wav`/`mp3`/`flac`/`ogg`/`opus`) | Exact on pinned Ergo checkpoints without tools/media; estimate elsewhere. Preserves exact OpenAI Cookbook totals (124, 101) and 24/24 Ergo fixtures |
| `openai_responses` | OpenAI Responses API (`instructions`, string or item-list `input`, `function_call`/`function_call_output`, `tools`, `text.format`, inline images/files) | Uses measured single-user framing for plain-text inputs where available; estimate for multi-item/tool payloads |
| `anthropic_messages` / `anthropic_messages_detailed` | All 20 Claude models (18 with measured single-user profiles): single-user, arbitrary multi-turn conversations, `system` (string or blocks), `tools`, `tool_use`/`tool_result`, `thinking`, base64 `image` and `document` (PDF) blocks | Estimate; matches 14/14 archived Haiku 4.5 receipts |
| `gemini_request` / `gemini_request_detailed` | All Google Gemini and Gemma models: `contents`, `systemInstruction`, `functionCall`/`functionResponse`, `tools`, `generationConfig.responseSchema`, and `inlineData` (images, PDFs, WAVs) | Estimate; matches 15/15 Google SDK fixtures across 16 Gemma-3-backed routes |

The CLI accepts JSON on stdin or `--file` with `chat MODEL`, `responses MODEL`, `request MODEL`, `profile MODEL` (auto-detecting canonical, OpenAI Chat, Anthropic Messages, or Gemini JSON), `trim-request MODEL`, `anthropic-messages MODEL`, and `gemini-request MODEL`, plus `info MODEL`, `fits MODEL`, `truncate MODEL`, `chunk MODEL`, `estimate MODEL` (`--min-strata`, `--max-strata`, `--max-sample-fraction`), `token-spans MODEL`, `compare MODELS`, `batch-jsonl MODEL FILE` (`--override-model`, `--continue-on-error`), `cost MODEL --input N --output M` (or `--file usage.json --batch`), and `.gitignore`-aware parallel directory counting via `count-dir MODEL DIR` (`--exclude`, `--sampled`). Pass `-q`/`--raw` for bare scalar output in shell scripts, and configure the artifact cache via `--cache`, `LEXCOUNT_CACHE`, or the default OS cache directory.

Use `Counter::profile_request(&Request, Option<&PriceSheet>)` for per-section token and optional input-cost attribution (`system`, each message, each tool definition, `response_format`, and residual `framing`, plus `top_contributors`), `Counter::token_spans(text)` for exact UTF-8 byte ranges per token on BPE/Metaspace/SentencePiece backends, `compare_text` / `compare_request` (and `CounterPool::compare_*`) for side-by-side multi-model cost and context routing, and `count_requests_batch` / `trim_requests_batch` for parallel batch processing.

## Native C, C++17, Swift, Ruby & Go bindings

All native language bindings link against the unified `lexcount_v2_*` C ABI ([bindings/include/lexcount.h](../bindings/include/lexcount.h)) built with `cargo build --release --locked --features ffi,parallel --lib`:

- **C++17**: Header-only RAII wrapper at [bindings/cpp/lexcount.hpp](../bindings/cpp/lexcount.hpp) (`lexcount::Counter`, `StreamCounter`, `CounterPool`).
- **Swift**: SwiftPM package at [bindings/swift/Package.swift](../bindings/swift/Package.swift) (`Counter`, `StreamCounter`, `CounterPool`).
- **Ruby**: Zero-dependency stdlib `Fiddle` wrapper at [bindings/ruby/lib/lexcount.rb](../bindings/ruby/lib/lexcount.rb) (`Lexcount::Counter.open`, `StreamCounter`, `CounterPool`, `compare_text`).
- **Go**: Idiomatic cgo module at [bindings/go/lexcount.go](../bindings/go/lexcount.go) (`github.com/lexcount/lexcount/bindings/go/v2`: `lexcount.Open`, `Counter`, `StreamCounter`, `CounterPool`).

## Budgeting and pricing

`check_context(input_tokens, reserved_output)` checks known input, output and combined limits. The result reports each overflow and remaining combined capacity. An unknown combined window gives `fits: null` unless a known limit already fails. A caller-supplied limits object replaces the model snapshot. Supply the complete serialized request count when enforcing a request budget.

`fits`, `truncate`, `chunks`, and `chunk_with` use the counter's raw-text method. `fits` short-circuits in O(1) for strictly byte-bounded BPE engines, and `truncate` probes incrementally while preserving the invariant `fits(s, b) => truncate(s, b) == s`. `chunk_with` adds `overlap_tokens` and `ChunkBoundary::{Token, Line, Paragraph, Sentence}` snapping, returning `{ text, start_byte, end_byte, tokens }`. For explicit control over special tokens inside literal user text (`<|endoftext|>`, `<|im_start|>`, `<bos>`), use `text_with_special(text, SpecialTokens::{Default, OrdinaryOnly, AllowAll})`. For ultra-high-bandwidth, low-energy estimation on large documents and multi-GB files on disk, use `estimate_sampled(text, SampleOptions)` or `estimate_file_sampled(path, SampleOptions)` (safe random-access `pread`/`seek_read` without loading the file into RAM; adaptive jittered stratified sampling with a 32-byte context halo / telescoping interior left-halo and Taylor-linearized successive-differences 95% confidence bounds `lower_bound_95`/`upper_bound_95`, reaching 83–337 GB/s on 16 MB at 0.01%–0.03% error and 142–311 GB/s on 512 MB disk files while falling back to exact on small inputs). For hard context admission, `check_context_sampled(text, reserved_output, limits, SampleOptions)` returns a definitive decision only from proven byte/output bounds or a full count of the selected method (marking `provisional: true` when the model itself is an estimate); callers accepting statistical sampling risk can opt into `check_context_sampled_provisional(...)` (or `provisional=True` / `--provisional-budget`). For live SSE streams, `counter.stream()` (and `Counter::stream_owned()` in Rust) returns an incremental `StreamCounter` (amortized O(N) on prose with flush seams; use `feed` / `feed_bytes` for O(1) lazy buffering with on-demand exact `tokens()` / `snapshot()` / `finish()` on unbroken seam-free runs) across Rust, Python, Node, C, C++17, Swift, Ruby, Go, and WASM that tracks incremental output deltas (including `push_bytes` / `feed_bytes` for split UTF-8 SSE frames, `reset()`, `estimate_cost_with_input()`, and `snapshot()` in Rust) and accrued output cost. Every `Count` reports a machine-readable `unit` (`tokens`, `audio_tokens`, `encoder_positions`, `codec_frames`, or `placeholders`), and `model_info` / `Model::capabilities()` exposes per-operation fidelity, measurement units, and pinned artifact/vision processor provenance (`data/vision_processors.json`). For OpenAI Responses payloads carrying `previous_response_id`/`conversation`/`prompt` or Gemini payloads carrying `cachedContent`, supply known server-side context via `openai_responses_with_prior` (`--prior-tokens`) or `gemini_request_detailed_with_cached` (`--cached-tokens`).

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

## Media

Image headers (`image_bytes` / `image_file`), PDFs (`pdf_bytes` / `pdf_file`, with `scanned_warning` when selectable text is empty), WAV files (`wav_bytes` / `wav_file`), compressed audio containers (`audio_bytes` / `audio_file` probing WAV, FLAC, OGG/Opus, and MP3 headers with opt-in `allow_resample`), and video duration/FPS estimation (`video`) all run locally without decoding pixels or PCM samples. Vision formulas also include `GeminiTiled`, `QwenVl28`, `QwenVl32`, `Llama4Vision`, and `Gemma4`; PDF rules include `Claude`, `Gemini25`, `GeminiEmbedding`, and `OpenAi`.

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

Default features are `fs`, `media` (`image`, `pdf`, `wav`), `portable-spm`, and `bundled-openai`. All 160 pinned `tokenizer.json` artifacts run natively in pure Rust with zero CMake or C++ dependencies. For a minimal text-only or no-filesystem deployment, use `default-features = false` and enable only the features you need. `parallel` enables `rayon` multi-threading for `text_batch`, request batches, `compare_*`, and core-adaptive intra-document parallelism. `cli` and `ffi` enable the command-line tool and unified `lexcount_v2_*` C ABI respectively. `wasm` and `wasm-slim` enable pure-Rust WebAssembly bindings without filesystem dependencies (`wasm-slim` omits bundled OpenAI tables for a smaller `.wasm` binary). Optional `hf-tokenizers` and `native-spm` remain available for differential reference verification.
