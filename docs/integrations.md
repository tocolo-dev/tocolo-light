# Integrating Tocolo Light

Use Light to rank documents, estimate request size or propose a shorter
history. If an overflow would break a request, verify the complete candidate
with the provider's counter or a matching exact tokenizer and template.
Use provider usage for billing.

## 1. Estimate raw text

Resolve a model once for repeated calls. A strict constructor rejects unknown
names. Choose `Estimator.for_model` in Python or `Estimator.forModel` in JS
only if a heuristic match or a fallback to Universal is acceptable. Log the
resolved family when that choice affects routing.

```python
import tocolo_light as tl

chunks = ["A short summary.", "Some source text."]
est = tl.Estimator("gpt-4o")
counts = est.tokens_batch(chunks)
print(est.family, counts, tl.tokens_range(chunks[0]))
```

```js
import { Estimator, tokensRange } from "tocolo-light";

const chunks = ["A short summary.", "Some source text."];
const est = new Estimator("claude");
console.log(est.family, est.tokensBatch(chunks), tokensRange(chunks[0]));
```

The smaller `tocolo-light/universal` entry point supports model-agnostic
estimation. Both JavaScript loaders compile Wasm from bytes at runtime.
Check that the host and its content security policy permit this. A host
that requires precompiled Wasm needs a separate integration.

## 2. Propose a shorter history

This example handles plain text chat with optional initial system or
developer instructions, a final user question and optional tool definitions.
The caller supplies the context limit, output reserve and any extra allowance
for media, provider overhead or a review margin. The result is a proposal.
The function rejects unsupported fields and raises when required messages
would be lost. Keep the original history for retries.

```python
import tocolo_light as tl

def propose_history(messages, *, model, context_limit, reserve_output,
                    tools=(), other_tokens=0):
    for amount in (context_limit, reserve_output, other_tokens):
        if type(amount) is not int or amount < 0:
            raise ValueError("Budgets must be non-negative integers")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty chat history")

    pins = 0
    for index, msg in enumerate(messages):
        if (not isinstance(msg, dict) or set(msg) - {"role", "content"}
                or not isinstance(msg.get("content"), str)):
            raise ValueError("Expected plain text messages")
        role = msg.get("role")
        if index == pins and role in ("system", "developer"):
            pins += 1
        elif role not in ("user", "assistant"):
            raise ValueError("Unexpected role or misplaced instruction")
    if messages[-1]["role"] != "user":
        raise ValueError("Expected a final user question")

    est = tl.Estimator(model)
    remaining = context_limit - reserve_output - other_tokens - est.tools_tokens(tools)
    if remaining < 0:
        raise ValueError("Reserves and tools exceed the context limit")
    plan = est.fit_messages(messages, max_tokens=remaining, keep_leading=pins)
    if plan.kept_leading != pins or plan.drop_end == len(messages):
        raise ValueError("Required instructions or newest question would be lost")

    # Start the retained conversation at a user turn.
    start = plan.drop_end
    while messages[start]["role"] == "assistant":
        start += 1
    return messages[:pins] + messages[start:]
```

`keep_leading` gives the first messages priority. A fit plan can retain
fewer of them than requested, or retain only the leading instructions.
Check both indices. The newest turn is a user message in this recipe, so
the loop always reaches one. A caller with tool calls and results should
group each exchange as an indivisible unit before trimming. Recheck the
provider's ordering rules before sending.

## 3. Count a changing section of a long prompt

Prepare a fixed prefix and suffix once. Each splice scans the replacement
text and joins the three fragments. Include separators in the fragments
exactly as they will be rendered.

```python
import tocolo_light as tl

est = tl.Estimator("claude")
prefix = est.prepare("Answer using the supplied notes.\n")
suffix = est.prepare("\nRespond in JSON.")

def prompt_tokens(query: str) -> int:
    return prefix.splice(query, suffix)
```

The result matches the `full` estimate of the concatenated raw text.
Model-specific request framing and provider prompt caching are separate.

## 4. Track streamed text

Extract the assistant's text deltas from the response first. Counting an
entire SSE or WebSocket payload would also count event framing, JSON keys
and escapes. The byte stream accepts UTF-8 split inside a code point.
Use one ordered producer per response and call `finish` to detect a partial
final character.

```python
import tocolo_light as tl

def response_tokens(text_bytes):
    stream = tl.Estimator("claude").stream()
    for chunk in text_bytes:
        stream.push_bytes(chunk)
    return stream.finish()
```

```rust
use tocolo_light::Estimator;

let mut stream = Estimator::new("claude")?.byte_stream();
stream.push_bytes(b"a\xf0\x9f")?;
stream.push_bytes(b"\x9a\x80")?;
let final_tokens = stream.finish()?;
```

Use `resume(prefix, known_tokens)` only for a known count of that exact
raw prefix. A provider's total input usage may include tools, media and
hidden framing. A rounded count also loses internal state. Copy a live
stream for a checkpoint that preserves the `full` estimate.

## 5. Split documents for retrieval

```python
import tocolo_light as tl

def index_chunks(document):
    est = tl.Estimator("gpt-4o")
    yield from est.chunks(document, max_tokens=512, overlap_tokens=64,
                          boundary="paragraph")
```

```rust
use tocolo_light::{ChunkOptions, Estimator, SplitBoundary};

let est = Estimator::new("gpt-4o")?;
let opts = ChunkOptions::new(512).with_overlap(64).with_boundary(SplitBoundary::Paragraph);
let chunks: Vec<&str> = est.chunks_with("First paragraph.\n\nSecond paragraph.", opts).collect();
```

Truncation and chunking use the `full` estimator even if the caller selected
another mode. Truncation returns a fitting UTF-8 prefix. A longer one may
also fit because the estimate can decrease as text is appended. If losing
any text matters, check the complete input first. A positive chunk budget
too small for one Unicode scalar still emits that scalar to make progress.
A scalar can be part of a larger grapheme. Overlap repeats text and counts
toward downstream work.

## 6. Verify hard limits

A 5% review band plus exact counts near seven fixed caps left zero false
fits in one [raw-text validation](accuracy.md). With 80 other available
budgets that approach left 53 false fits. Neither a safety margin nor the
highest value in `tokens_range` guarantees that a request fits.

Build the final payload, include the output reserve, and count again
whenever the model, template, schema or media changes. If verification
is unavailable, use an explicit fallback or stop the request when a hard
limit matters. Avoid treating an exception, an empty plan or an unknown
model as a successful zero-token estimate.

## 7. Add tools and attachments

```python
import tocolo_light as tl

tools = [{"name": "search", "parameters": {"type": "object"}}]
messages = [{"role": "user", "content": "Describe the image."}]
model = "gpt-6-astra"
est = tl.Estimator(model)
image = tl.MediaEstimator(model).image(2048, 2048, detail="high")
estimate = est.chat_tokens(messages) + est.tools_tokens(tools) + image.total
```

The supported message fields are role, content and optional name.
Account separately for top-level instructions, tool-call arguments and
identifiers, non-text blocks and provider-specific fields. For structured
requests, review [multipart and schema rules](media.md) and supply the
same serialized schema to every adapter if spelling matters. A media model
needs a specific supported ID. Inspect clipping flags for long audio.

## 8. Use the CLI from another process

```sh
tocolo-light --dir src --top 10 -m claude
tocolo-light --jsonl --file eval.jsonl -m gpt-4o
tocolo-light --chunks 256 --overlap 32 --split word --json --file docs/v3.md
tocolo-light --compare --file prompt.md
tocolo-light --range --json --file prompt.md
tocolo-light --chat -m claude --json --file request.json
tocolo-light -m gpt-6-astra --media image:2048x2048:high --json
tocolo-light -m google/gemini-3-flash-preview --media video:320x176:10000:auto:sound --json
```

Pass text on stdin or as a single argument after `--`. Select the model
explicitly with `-m`. The CLI ignores an embedded request's `model` field.
Use informational flags alone. Only `--file` and `--dir` take repeated values.

`--fits N` returns 0 when the estimate fits, 1 when over budget and 2 on
error. Read the estimator's own exit status in a pipeline. A closed output
pipe still lets the budget check finish. For `--lines` and `--jsonl` the
budget applies to the sum of records. Only JSONL records with `messages`
receive chat framing and automatic tool counting.

Directory reports count readable UTF-8 files. Unreadable or invalid UTF-8
entries cause exit 2 with a budget. Excluded build directories and symlinks
inside the tree are outside the scan. The total includes files beyond
the `--top` display limit. Bound input sizes in the calling application.
A single long line, file or request can require memory proportional to
its size. Fitting an iterator also requires saving the history for a
reverse pass.
