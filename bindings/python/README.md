# Tocolo Light for Python

Estimate raw text tokens locally with an embedded native library. No tokenizers,
API keys, downloads or third-party runtime dependencies. Python 3.10 or later.

```python
from tocolo_light import Estimator, V3Estimator, estimate, estimate_v3, families, tokens_v3

# No-arg drop-in replacement for len(text) // 4 (model-agnostic universal profile):
print(tokens_v3("hello world"))
print(estimate_v3("hello world"))

# Unified v3 engine with 1-word shorthands ("gpt", "claude", "gemini", ...) or loose fallback:
v3 = V3Estimator("claude", mode="selective")
dyn = V3Estimator.for_model("gpt-6-mini-2027")  # never crashes; falls back to "universal"
print(v3.tokens_batch(["hello world", "fn main() {}", "中文🚀"]))
print(v3.fits("hello world", 10), v3.truncate("The quick brown fox...", 4))
stream = v3.stream()
stream.push("hello ")
stream.push("world")
frag = v3.prepare("system prompt\n").join(v3.prepare("user query"))
print(stream.tokens(), frag.tokens())

# Existing v1 API remains unchanged:
counter = Estimator("gpt-4o", mode="balanced")
print(counter.tokens("hello world"), families())
```

Resolve the model once for repeated calls. Modes are `tiny` (32 bytes), `fast` (256 bytes),
`balanced` (1,024 bytes) and `full` (every byte). All four are approximate.
UTF-8 bytes are validated in full. CPython can reuse the UTF-8 view of a
string after its first conversion. Use a tokenizer for strict limits and
provider usage for billing. These estimates exclude request framing and media.

Build a portable wheel from the repository with `python3 scripts/package.py --only python`.
Add `--abi3` for a second wheel accelerated with the CPython 3.10+ stable ABI on
macOS or Linux. That build needs a C compiler and Python development headers.
Install locally with `python3 -m pip install --no-index --find-links=dist tocolo-light==0.1.0`.
For a source checkout using the portable binding, set `TOCOLO_LIGHT_LIBRARY` to the absolute path of
the built native library and add `bindings/python` to `PYTHONPATH`.
