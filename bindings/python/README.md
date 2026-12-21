# Tocolo Light for Python

Fast offline token estimation for UTF-8 text, chat message lists, and
multimodal metadata with an embedded native library. No tokenizers, API keys,
downloads, or third-party runtime dependencies. Python 3.10 or later.

```python
import tocolo_light as tl

# Zero-arg drop-in replacement for len(text) // 4 (model-agnostic universal profile):
print(tl.tokens("hello world"))
print(tl.estimate("hello world"))

# Model-aware estimation with full IDs, 1-word shorthands, or loose fallback:
est = tl.Estimator("claude", mode="selective")
dyn = tl.Estimator.for_model("gpt-6-mini-2027")  # never raises; falls back to "universal"
print(est.tokens_batch(["hello world", "fn main() {}", "中文🚀"]))
print(est.fits("hello world", 10), est.truncate("The quick brown fox...", 4))

# Zero-alloc streaming + O(1) resume (70.5 ns/push in abi3) & associative Fragment splicing:
stream = est.resume("You are helpful.\n", known_tokens=4)
stream.push("Explain Rust lifetimes.")
frag = est.prepare("system prompt\n").join(est.prepare("user query"))
print(stream.tokens(), frag.tokens(), frag.averaged_tokens())

# Chat message lists & 5-10 ns metadata-only multimodal accounting:
print(est.chat_tokens([{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hi!"}]))
print(tl.MediaEstimator("gpt-6-astra").image(2048, 2048, "high").total)  # 3000

# Legacy v1 API remains available under V1Estimator / estimate_v1:
legacy = tl.V1Estimator("gpt-4o", mode="balanced")
print(legacy.tokens("hello world"), tl.families())
```

Resolve the model once for repeated calls. Unified modes are `selective`
(default), `balanced`, `fast`, `tiny`, and `full` (matches `Stream` and
`Fragment` bit-for-bit). All modes estimate; use a real tokenizer for strict
context limits and provider usage for billing.

Build wheels from the repository with `python3 scripts/package.py --only python --abi3`
(producing both the CPython 3.10+ `abi3` accelerator wheel and the portable
`ctypes` wheel) and install locally with
`python3 -m pip install --no-index --find-links=dist --no-deps tocolo-light==0.1.0`.
