# Tocolo Light for Python

Fast offline token estimation for UTF-8 text, chat message lists, tool schemas,
RAG chunking, and multimodal metadata with an embedded native library. No
tokenizers, API keys, downloads, or third-party runtime dependencies. Python
3.10 or later.

```python
import tocolo_light as tl

# Estimate raw text with the model-agnostic Universal profile.
print(tl.tokens("hello world"))                            # ~234 ns in cp310-abi3
print(tl.tokens_range("hello world 中文🚀"))                # TokenRange(low, median, high)
print(tl.tokens_batch(["hello world", "fn main() {}"]))    # ~0.13 ms per 1,000 docs in abi3

# Model-aware estimation, boundary-aware truncation, and overlapping RAG chunking:
est = tl.Estimator("claude", mode="selective")
dyn = tl.Estimator.for_model("gpt-6-mini-2027")            # loose resolution for a valid model string
print(est.fits("hello world", 10), est.truncate("The quick brown fox...", 4, boundary="word"))
markdown_doc = "# Guide\n\n" + "A paragraph of text. " * 100
chunks = list(est.chunks(markdown_doc, max_tokens=256, overlap_tokens=32, boundary="word"))

# Stream text or UTF-8 bytes and resume from a known prefix count.
prefix = "You are helpful.\n"
stream = est.resume(prefix, known_tokens=est.prepare(prefix).tokens())
stream.push_bytes(b"Explain Rust lifetimes.")
stream.finish()
frag = est.prepare("system prompt\n").join(est.prepare("user query"))
print(stream.tokens(), frag.tokens(), frag.averaged_tokens())

# Chat, tools, window fitting and media metadata.
messages = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hi!"}]
print(est.chat_tokens(messages))
print(est.tools_tokens([{"name": "search", "description": "Search docs", "parameters": {"q": "string"}}]))
plan = est.fit_messages(messages, max_tokens=8192, keep_leading=1)
print(tl.MediaEstimator("gpt-6-astra").image(2048, 2048, "high").total)  # 3000

# Legacy v1 API remains available under V1Estimator / estimate_v1:
legacy = tl.V1Estimator("gpt-4o", mode="balanced")
print(legacy.tokens("hello world"), tl.families())
```

Resolve the model once for repeated calls. Unified modes are `selective`
(default), `balanced`, `fast`, `tiny`, and `full` (matches `Stream` and
`Fragment` bit-for-bit). All modes estimate. Use a real tokenizer for strict
context limits and provider usage for billing.

Before applying a fit plan, check `plan.kept_leading` and `plan.drop_end`.
A tight budget can drop a required instruction or the newest question.
Reserve room for tools, media and output before fitting. Truncation uses
the `full` estimate and can stop before the last fitting prefix. A positive
chunk budget smaller than one Unicode scalar still emits that scalar.

Use `resume` only for a count of the same raw prefix. Copy a live stream
for an identical continuation. Stream operations are synchronized. Use one producer for ordered chunks.
CPython environments that restrict extension loading in subinterpreters use
the portable backend when `ctypes` is available. Some Python 3.12 isolated
interpreters cannot import `ctypes` and are unsupported.

Build wheels from the repository with `python3 scripts/package.py --only python --abi3`
(producing both the CPython 3.10+ `abi3` C accelerator wheel on macOS, Linux, and
Windows MSVC and the portable `ctypes` wheel) and install locally with
`python3 -m pip install --no-index --find-links=dist --no-deps tocolo-light==0.1.0`.
