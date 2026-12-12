# Tocolo for Python

Count text in process with Python 3.11 or newer. The `tocolo-native` wheel
includes the Rust engine and the GPT-4o tokenizer. This example works offline.

```python
from tocolo import Counter

with Counter("gpt-4o", exact_text=True) as counter:
    assert counter.text_batch(["hello world", ""]) == [2, 0]
    result = counter.text("hello world")
    print(result["tokens"], result["quality"])  # 2 exact
```

In a service, open one counter per model and keep it until shutdown. Use
`text_tokens(text)` for a single integer or `text_batch(texts)` for a list.

`exact_text=True` rejects raw text estimates. Some models need a separately
installed tokenizer. To allow estimates, omit that option and inspect
`result["quality"]` and `result["method"]`. Chat formatting, tools and media
can add tokens to a provider's total.
