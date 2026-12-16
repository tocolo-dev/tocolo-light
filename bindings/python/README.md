# Tocolo Light for Python

Estimate raw text tokens locally with an embedded native library. No tokenizers,
API keys, downloads or third-party runtime dependencies. Python 3.10 or later.

```python
from tocolo_light import Estimator, estimate, families

print(estimate("hello world"))
counter = Estimator("gpt-4o", mode="balanced")
print(counter.tokens("hello world"))
print(counter.estimate("こんにちは").sampled_bytes)
print(families())
```

Resolve the model once for repeated calls. Modes are `tiny` (32 bytes), `fast` (256 bytes),
`balanced` (1,024 bytes) and `full` (every byte). All four are approximate.
UTF-8 bytes are validated in full. CPython can reuse the UTF-8 view of a
string after its first conversion. Use a tokenizer for strict limits and
provider usage for billing. These estimates exclude request framing and media.

To build a local wheel from the repository, run `python3 scripts/package.py --only python`.
For a source checkout, set `TOCOLO_LIGHT_LIBRARY` to the absolute path of
the built native library and add `bindings/python` to `PYTHONPATH`.
