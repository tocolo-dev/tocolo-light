# SDK & Framework Integration Cookbook

Copy-paste recipes for replacing `chars / 4` or heavy local tokenizers across
common LLM stacks using Tocolo Light's zero-dependency offline engine.

## 1. Drop-In Replacement for `chars / 4` and `tiktoken`

### Python

```python
import tocolo_light as tl

# Zero-arg model-agnostic drop-in (8.87% WAPE vs 34.2% for len(text) // 4):
n = tl.tokens(text)

# Model-agnostic conservative rate-limiter (worst-case ceiling across 10 frontier models):
r = tl.tokens_range(text)
if r.high > 8192:
    text = tl.Estimator("universal").truncate(text, 8192)

# Fast batch indexing (single CPython abi3 call over 10,000 RAG chunks):
counts = tl.tokens_batch(chunks, model="gpt-4o")
```

### TypeScript / JavaScript (Node, Browser, Next.js Edge, Cloudflare Workers)

```ts
import { Estimator, tokens, tokensBatch, tokensRange } from "tocolo-light";

// Synchronous — zero async WASM init, zero network calls:
const n = tokens(text);
const { low, median, high } = tokensRange(text);
const counts = tokensBatch(chunks, "claude");
```

## 2. OpenAI SDK (Chat Messages, Streaming & Budget Guard)

```python
import tocolo_light as tl

est = tl.Estimator.for_model(model_name)  # matches future snapshots; falls back to universal

# Fast pre-flight chat budget check (includes role/content/name + template framing):
est_tokens = est.chat_tokens(messages)
if est_tokens > max_context - reserve_output:
    # Trim older turns or truncate tool output in O(budget) time:
    messages[-1]["content"] = est.truncate(messages[-1]["content"], 4096)

# Account for image attachments in 5–10 ns (no image decoding):
img_tokens = tl.MediaEstimator("gpt-6-astra").image(width, height, detail="high").total
```

## 3. Anthropic Claude (O(1) Prompt Caching & Splicing)

When a large static system prompt + tool docs prefix stays constant across
thousands of user queries, pre-score it **once** into a 64-byte `Fragment` and
splice each dynamic user turn in **~25–64 ns**:

```python
import tocolo_light as tl

est = tl.Estimator("claude")
sys_frag = est.prepare(large_system_prompt)
suffix_frag = est.prepare("\nRespond in JSON.")

def prompt_tokens(user_query: str) -> int:
    return sys_frag.splice(user_query, suffix_frag)
```

## 4. SSE / TCP / WebSocket Byte-Stream Tracking (`push_bytes`)

Network chunks can split multi-byte UTF-8 characters (CJK, emoji) mid-codepoint.
Use `ByteStream` in Rust or `Stream.push_bytes` / `stream.pushBytes` in Python
and JS to track growing responses incrementally with zero caller-side buffering:

```python
import tocolo_light as tl

stream = tl.Estimator("claude").resume(known_prompt, known_tokens=api_input_tokens)
for raw_bytes in sse_byte_chunks:
    running_total = stream.push_bytes(raw_bytes)
final_total = stream.finish()  # validates no truncated trailing UTF-8 sequence
```

```rust
use tocolo_light::Estimator;

let mut stream = Estimator::new("claude")?.byte_stream();
for raw_chunk in incoming_tcp_chunks {
    let running = stream.push_bytes(raw_chunk)?;
}
let final_tokens = stream.finish()?;
```

## 5. RAG Chunking (LangChain / LlamaIndex Replacement)

```python
import tocolo_light as tl

est = tl.Estimator("gpt-4o")
chunks = list(est.chunks(markdown_document, max_tokens=512))
```

## 6. CLI Workflows (CI Pipelines, Shell Scripts, Prompt Auditing)

```sh
# Compare token count across 10 frontier families + chars/4 simultaneously:
tocolo-light --compare --file prompt.md

# Print conservative frontier spread (low median high):
tocolo-light --range --json --file prompt.md

# Score an OpenAI/Anthropic messages JSON payload directly:
tocolo-light --chat -m claude --json --file request.json

# Account for image, audio, or video metadata without decoding media files:
tocolo-light -m gpt-6-astra --media image:2048x2048:high --json
tocolo-light -m google/gemini-3-flash-preview --media video:320x176:10000:auto:sound --json
```

> **Note:** All counts are offline estimates. For strict billing or exact hard
> context limits, use full Tocolo with the target model's exact tokenizer (or
> guard with `tokens_range(text).high` / a safety margin).
