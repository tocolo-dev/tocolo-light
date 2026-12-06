# Application integration

## Counter lifetime

Reuse a counter across calls. A pool deduplicates tokenizer engines for models that share the same digest, format, vocabulary and segmentation options. Pools belong to the application. Opening two pools with different cache directories isolates those caches. Failed opens can be retried after provisioning. Closing a pool releases its ownership of engines and existing counters keep working. A new pool observes changes to previously loaded files.

```python
from lexcount import CounterPool

with CounterPool("./tokenizers") as pool:
    with pool.open("Amazon-FMR/Ergo", exact_text=True) as ergo:
        print(ergo.text_batch(["hello", "hello again"]))
```

`text_batch` returns integers in input order. Call `text` for the method and quality of that counter. Single text, raw batch and media buffers preserve embedded NULs. Other models and supported inputs can be discovered with `models()` or `model_info(id)` in Python and `models()` or `modelInfo(id)` in Node. Exact catalog IDs take priority. The catalog provider may prefix the ID, as in `openai/gpt-4o`. IDs are case-sensitive.

## Structured requests

| Adapter | Verified scope | Result |
| --- | --- | --- |
| `chat` with GPT-4o | `gpt-4o`, `gpt-4o-mini`, `gpt-4o-2024-08-06`. System, user and assistant text turns, optional names, and function declarations with flat scalar properties and string enums | Estimate for Chat Completions. The published named-message example returns 124 and the tool example returns 101. [OpenAI Cookbook](https://developers.openai.com/cookbook/examples/how_to_count_tokens_with_tiktoken) |
| `chat` with Ergo | Three Amazon-FMR checkpoints and three hosted routes. Default or supplied system/developer messages, user and assistant text, historical assistant reasoning, and the default thinking generation prompt | Exact for the pinned checkpoint template. Hosted aliases use an estimate. [Amazon template](https://huggingface.co/Amazon-FMR/Ergo/blob/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/chat_template.jinja) |
| `anthropic_messages` / `anthropicMessages` | 18 Claude IDs accept a single user string or one text block. Haiku 4.5 also accepts one user turn with a system string, or a user/assistant/user exchange with no system prompt. | Estimate. Across three RubyLLM revisions there are 14 distinct Haiku receipts, including three three-turn receipts. [Public requests and expected counts](../tests/fixtures/anthropic_chat.json) |
| `gemini_request` / `geminiRequest` | The 16 Google SDK profiles mapped to the pinned Gemma 3 tokenizer. REST-style `contents`, text parts, function calls and results, `systemInstruction`, function declarations and `generationConfig.responseSchema` | Estimate for the hosted API using the SDK's local rules. Each countable string is encoded independently. [Google SDK](https://github.com/googleapis/python-genai/blob/d4c3c9efa278a0022392baf8386b0a0e4dec5125/google/genai/local_tokenizer.py) |

Pass the supported input fields as a dictionary or object. In Rust, deserialize the JSON to `ChatRequest`, `AnthropicMessages` or `GeminiRequest`. The adapters reject unrecognized fields and unavailable profiles. For example, OpenAI assistant tool-call history, Ergo tool schemas, non-text Gemini parts and longer Claude conversations need further coverage. Exactness for raw text is independent of request-level fidelity. The CLI accepts JSON on stdin with `chat MODEL`, `anthropic-messages MODEL` and `gemini-request MODEL`.

## Budgeting and pricing

`check_context(input_tokens, reserved_output)` checks known input, output and combined limits. The result reports each overflow and remaining combined capacity. An unknown combined window gives `fits: null` unless a known limit already fails. A caller-supplied limits object replaces the model snapshot. Supply the complete serialized request count when enforcing a request budget.

`fits`, `truncate` and `chunks` on the Rust counter use its selected raw-text method. Truncation returns a verified fitting UTF-8 prefix. It can underfill the budget because token counts can decrease when text is extended. Chunks are disjoint, preserve the source bytes and are counted independently. Chunking can fail when the budget cannot accommodate a probed nonempty prefix. An estimated tokenizer provides an estimated fit.

`BatchPlanner` accepts per-item counts, a token cap, an item cap and fixed token overhead per batch. The default order in the bindings preserves input order. `first_fit_decreasing` tries larger items first, with ties resolved by original order. Each output batch contains the original indices and its total including overhead. An oversize item returns an error.

Price-sheet rates are **integer microdollars per million tokens**. For example, an input rate of 2,500,000 means USD 2.50 per million tokens. Usage fields are disjoint. Subtract cached input from ordinary input, and subtract separately priced reasoning from ordinary output before supplying both categories. The result contains per-category trillionths of a dollar and an exact decimal USD total. Missing rates for nonzero usage return an error. Models with tiered or unsupported rates are excluded from the bundled sheet. Copy and replace a sheet when a contract, tier, or newer price applies.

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

For each supported model, image header bytes and an image file use the same dimensions rule. WAV files and byte buffers use the same header parser, direction, channel restrictions and sample-rate checks. PDF bytes and files use the same document parser. In Python use `image_bytes`, `wav_bytes`, and `pdf_bytes`. In Node use `imageBytes`, `wavBytes`, and `pdfBytes` with a Uint8Array or Buffer. Consult the model entry for supported modalities.

## WebAssembly

Build from the checkout with the wasm32 standard library and the wasm-bindgen CLI version matching Cargo.lock.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked wasm-bindgen-cli --version 0.2.130
cargo build --locked --release --target wasm32-unknown-unknown --no-default-features --features wasm
wasm-bindgen target/wasm32-unknown-unknown/release/lexcount.wasm --target web --out-dir dist/wasm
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

`Counter.fromArtifact(id, bytes, exact)` accepts a Uint8Array from application storage. It verifies the pinned digest before opening the tokenizer. `quality()` and `method()` expose the raw counting profile. `chatJson(json)`, `anthropicMessagesJson(json)` and `geminiRequestJson(json)` accept their corresponding request shapes. Run `python3 scripts/package_wasm.py` to create a distributable browser npm archive with the JavaScript loader, WebAssembly binary, TypeScript declarations and license notices. The Node smoke test also loads a Hugging Face tokenizer and a SentencePiece reference from bytes when a test cache is available.

## Cargo features

Default features are `portable-spm` and `media`. The latter enables `image`, `pdf` and `wav` readers. For a small text-only deployment, use `default-features = false` and enable `portable-spm` if its model formats are needed. `cli` and `ffi` each enable the media readers. The optional `native-spm` selects Google's C++ implementation and requires its native build toolchain. When both SentencePiece features are selected, the native reference takes precedence.
