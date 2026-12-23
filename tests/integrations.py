"""Run the integration guide as a client of an installed Python wheel."""

import re
from pathlib import Path

import tocolo_light as tl

guide = Path(__file__).resolve().parents[1] / "docs/integrations.md"
examples = re.findall(r"```python\n(.*?)\n```", guide.read_text(encoding="utf-8"), re.DOTALL)
functions = {}
for example in examples:
    scope = {}
    exec(compile(example, str(guide), "exec"), scope)
    for name in ("propose_history", "prompt_tokens", "response_tokens", "index_chunks"):
        if name in scope:
            functions[name] = scope[name]

model = "gpt-4o"
est = tl.Estimator(model)
propose = functions["propose_history"]
pins = [
    {"role": "system", "content": "Answer from the source."},
    {"role": "developer", "content": "Only cite matching lines."},
]
query = {"role": "user", "content": "What was the outcome?"}
reply = {"role": "assistant", "content": "An older answer."}
history = pins + [query, reply, query]
original = [row.copy() for row in history]
tools = [{"name": "search", "parameters": {"type": "object"}}]
reserves = dict(model=model, reserve_output=64, other_tokens=27, tools=tools)
overhead = 64 + 27 + est.tools_tokens(tools)
minimum = overhead + est.chat_tokens(pins + [query])
complete = overhead + est.chat_tokens(history)
assert propose(history, context_limit=complete, **reserves) == history
assert propose(history, context_limit=minimum, **reserves) == pins + [query]
assert propose([query], context_limit=minimum, **reserves) == [query]
# The raw plan can include a reply whose question was evicted.
assert propose(history, context_limit=complete - 1, **reserves) == pins + [query]
assert history == original

for rows, cap in [
    ([], complete),
    (history, overhead - 1),
    (history, overhead + est.chat_tokens(pins[:1])),
    (history, minimum - 1),
    (history, False),
    (history, -1),
    (pins + [reply], complete),
    ([query, pins[0], query], complete),
    ([{"role": "tool", "content": "search result"}, query], complete),
    ([{"role": "assistant", "content": "", "tool_calls": []}, query], complete),
    ([{"role": "user", "content": [{"text": "multimodal"}]}], complete),
]:
    try:
        propose(rows, context_limit=cap, **reserves)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Unsafe history accepted at {cap}")
assert history == original

full = tl.Estimator("claude", mode="full")
text = "a🚀界"
encoded = text.encode()
for pos in range(len(encoded) + 1):
    assert functions["response_tokens"]([encoded[:pos], encoded[pos:]]) == full.tokens(text)
try:
    functions["response_tokens"]([encoded[:-1]])
except ValueError:
    pass
else:
    raise AssertionError("Incomplete final scalar accepted")
assert functions["prompt_tokens"](text) == full.tokens(
    "Answer using the supplied notes.\n" + text + "\nRespond in JSON."
)
chunks = list(functions["index_chunks"]("Paragraph.\n\n" * 1000))
assert len(chunks) > 1
assert all(tl.Estimator(model, mode="full").tokens(chunk) <= 512 for chunk in chunks)
print("Integration guide OK")
