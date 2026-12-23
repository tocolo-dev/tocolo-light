# SDK & Framework Integration Cookbook

Copy-paste recipes for replacing `chars / 4` or heavy local tokenizers across
common LLM stacks using Tocolo Light's zero-dependency offline engine.

## 1. Drop-In Replacement for `chars / 4` and `tiktoken`

### Python

```python
import tocolo_light as tl

# Zero-arg model-agnostic drop-in (7.56% Ex19 / 8.89% All26 WAPE vs 34.2% for len(text) // 4):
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

For size-constrained edge runtimes (Cloudflare Workers Free Tier `1 MiB`
compressed cap, Deno Deploy, Vercel Edge), import the **`311.1 KiB` raw /
`192.3 KiB` gz9** universal-only subpath:

```ts
import { Estimator, tokens } from "tocolo-light/universal";

export default {
  async fetch(req: Request) {
    const body = await req.text();
    return Response.json({ tokens: tokens(body) });
  },
};
```

## 2. OpenAI SDK (Chat Messages, Streaming & Budget Guard)

```python
import tocolo_light as tl

est = tl.Estimator.for_model(model_name)  # matches future snapshots; falls back to universal

# Pre-flight chat + tool schema budget check and O(N) sliding-window eviction:
tool_tokens = est.tools_tokens(tools)
plan = est.fit_messages(messages, max_tokens=max_context - reserve_output - tool_tokens, keep_leading=1)
if plan.dropped_count:
    messages = messages[:plan.kept_leading] + messages[plan.drop_end:]

# Or truncate a single oversized tool output cleanly on a word boundary:
messages[-1]["content"] = est.truncate(messages[-1]["content"], 4096, boundary="word")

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

## 5. Boundary-Aware Overlapping RAG Chunking (LangChain / LlamaIndex Replacement)

```python
import tocolo_light as tl

est = tl.Estimator("gpt-4o")
chunks = list(est.chunks(markdown_document, max_tokens=512, overlap_tokens=64, boundary="paragraph"))
```

```rust
use tocolo_light::{ChunkOptions, Estimator, SplitBoundary};

let est = Estimator::new("gpt-4o")?;
let opts = ChunkOptions::new(512).with_overlap(64).with_boundary(SplitBoundary::Paragraph);
let chunks: Vec<&str> = est.chunks_with(markdown_document, opts).collect();
```

## 6. Empirical 5% Context-Window Safety Guard (`0` False Fits Across 49,438 Agent Histories)

On long-context agent transcripts (`fresh`, `shapes`, `confirm`), applying a **5%
safety headroom** drove false-fit overflows (`FF@5%`) to **0 / 49,438** in
default `Selective` mode:

```python
import tocolo_light as tl

est = tl.Estimator("claude")
safe_budget = int(200_000 * 0.95)  # 5% empirical headroom -> 0 overflows across 49,438 agent runs
plan = est.fit_messages(messages, max_tokens=safe_budget, keep_leading=1)
trimmed = messages[:plan.kept_leading] + messages[plan.drop_end:]
```

```ts
import { Estimator } from "tocolo-light";

const est = new Estimator("gpt-4o");
const safeBudget = Math.floor(128_000 * 0.95);
if (!est.fits(prompt, safeBudget)) {
  prompt = est.truncate(prompt, safeBudget, "paragraph");
}
```

## 7. Modern Agent & Edge Frameworks (Vercel AI SDK, Raw Provider SDKs, PydanticAI / LangGraph / Strands)

### Vercel AI SDK / Next.js Edge / Cloudflare Workers (`191 KiB` gz9 WASM)

```ts
// Sub-200 KiB gzipped, synchronous (~4 ms cold boot), zero network calls:
import { Estimator } from "tocolo-light/universal";

const est = new Estimator();

export function trimForEdge(messages: { role: string; content: string }[], limit = 16_000) {
  const safeLimit = Math.floor(limit * 0.95);
  const plan = est.fitMessages(messages, safeLimit, 1);
  return [...messages.slice(0, plan.keptLeading), ...messages.slice(plan.dropEnd)];
}
```

### Raw OpenAI / Anthropic / Gemini SDKs & Python Agent Loops (PydanticAI, LangGraph, Strands)

```python
import tocolo_light as tl

def guard_request(model: str, messages: list[dict], tools: list[dict], context_limit: int) -> list[dict]:
    # Never crashes on new model IDs — falls back to Universal if unrecognized:
    est = tl.Estimator.for_model(model)
    tool_budget = est.tools_tokens(tools)
    safe_msg_budget = max(0, int(context_limit * 0.95) - tool_budget)
    plan = est.fit_messages(messages, max_tokens=safe_msg_budget, keep_leading=1)
    return messages[:plan.kept_leading] + messages[plan.drop_end:]
```

## 8. CLI Workflows (Codebase Profiling, JSONL Datasets, Chunking, Prompt Auditing)

```sh
# Profile an entire codebase (skips .git, target, node_modules, binaries) & show top 10 files:
tocolo-light --dir src --top 10 -m claude

# Score every line of a JSONL prompt/eval dataset:
tocolo-light --jsonl --file eval.jsonl -m gpt-4o

# Split a document into overlapping word-boundary chunks directly from the CLI:
tocolo-light --chunks 256 --overlap 32 --split word --json --file docs/v3.md

# Compare token count across 10 frontier families + chars/4 simultaneously:
tocolo-light --compare --file prompt.md

# Print conservative frontier spread (low median high):
tocolo-light --range --json --file prompt.md

# Score an OpenAI/Anthropic messages + tools JSON payload directly:
tocolo-light --chat -m claude --json --file request.json

# Account for image, audio, or video metadata without decoding media files:
tocolo-light -m gpt-6-astra --media image:2048x2048:high --json
tocolo-light -m google/gemini-3-flash-preview --media video:320x176:10000:auto:sound --json
```

> **Note:** All counts are offline estimates. For strict billing or exact hard
> context limits, use full Tocolo with the target model's exact tokenizer (or
> guard with `tokens_range(text).high` / a safety margin).
