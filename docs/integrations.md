# SDK & Framework Integration Cookbook

Copy-paste recipes for replacing `chars / 4` or heavy local tokenizers across
common LLM stacks using Tocolo Light's zero-dependency offline engine.

## 1. Drop-In Replacement for `chars / 4` and `tiktoken`

### Python

```python
import tocolo_light as tl

# Zero-arg model-agnostic drop-in (7.56% Ex19 / 8.89% All26 WAPE vs 34.2% for len(text) // 4):
n = tl.tokens(text)

# Compare estimates. The largest estimate can still undercount real tokens.
r = tl.tokens_range(text)
print(r.low, r.median, r.high)

# Fast batch indexing (single CPython abi3 call over 10,000 RAG chunks):
counts = tl.tokens_batch(chunks, model="gpt-4o")
```

### TypeScript / JavaScript (Node and browsers)

```ts
import { Estimator, tokens, tokensBatch, tokensRange } from "tocolo-light";

// Synchronous — zero async WASM init, zero network calls:
const n = tokens(text);
const { low, median, high } = tokensRange(text);
const counts = tokensBatch(chunks, "claude");
```

The `tocolo-light/universal` subpath uses a smaller WASM binary. Both
loaders compile WASM from bytes at runtime. They require a host that permits
this operation. In particular, these imports fail in Cloudflare Workers
where a precompiled module is required.

```ts
import { tokens } from "tocolo-light/universal";
console.log(tokens("A small document"));
```

## 2. OpenAI SDK (Chat Messages, Streaming & Budget Guard)

For multipart messages and tools, read [the serialization notes](media.md).
The CLI and the Python and JavaScript bindings use different conventions.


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

# Estimate image attachments from metadata without decoding them.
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

## 6. Budget estimates and exact verification

A 5% review band plus an exact second count left zero false fits at seven
fixed caps in a raw-text [validation run](accuracy.md). Other budgets
produced false fits. A call to `fits`, `truncate` or `fit_messages` alone
performs no exact verification. Tool schemas, chat framing, media, provider
defaults and output reserves all affect the available room.

For soft limits, estimate a provisional history and check the pinned
messages before using the result. A plan can drop a pinned instruction
or the newest message if it is too long.

```python
import tocolo_light as tl

def propose_history(messages, budget, model):
    estimator = tl.Estimator(model)
    plan = estimator.fit_messages(messages, max_tokens=budget, keep_leading=1)
    kept = messages[:plan.kept_leading] + messages[plan.drop_end:]
    if messages and (plan.kept_leading == 0 or kept[-1] is not messages[-1]):
        raise ValueError("Required messages do not fit the estimated budget")
    return kept
```

For a hard limit, verify the complete serialized request with a supported
exact tokenizer or the provider's counting service. Include tools and
media and leave space for generation. Some providers do not expose all
packaging costs.

## 7. SDK integration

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

# Show the spread of the estimates (low, Universal, high):
tocolo-light --range --json --file prompt.md

# Score an OpenAI/Anthropic messages + tools JSON payload directly:
tocolo-light --chat -m claude --json --file request.json

# Account for image, audio, or video metadata without decoding media files:
tocolo-light -m gpt-6-astra --media image:2048x2048:high --json
tocolo-light -m google/gemini-3-flash-preview --media video:320x176:10000:auto:sound --json
```

All counts are estimates. Consult the provider's usage report for billing.
The range shows the spread of estimates, and a safety margin can reduce risk.
Neither supplies a guaranteed upper bound.

For scripts, `--fits N` returns 0 within budget, 1 over budget and 2 on error.
Closing the output pipe early still lets the budget check finish. When you use
a pipeline, read the estimator's own exit status. A directory report counts
readable UTF-8 files and reports skipped entries. With a budget, unreadable or
invalid UTF-8 entries cause exit 2. Excluded build directories and symlinks
inside the tree are outside the scan. The total includes files beyond any
`--top` display limit.
