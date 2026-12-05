"""Run against an installed wheel or the source adapter with LEXCOUNT_LIBRARY."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lexcount import Counter

fixtures = Path(__file__).parent / "fixtures"
with Counter("gpt-4o", exact_text=True) as c:
    assert c.text("hello world") == {
        "tokens": 2,
        "quality": "exact",
        "method": "o200k_base",
    }
    for text in ["", "a\x00b", "🧪 فارسی"]:
        assert c.text(text) == c.count({"op": "text", "text": text})
    with ThreadPoolExecutor(4) as pool:
        assert all(r["tokens"] == 1 for r in pool.map(c.text, ["ok"] * 64))
    assert c.image(1024, 1024, "high")["tokens"] == 765
try:
    c.text("closed")
    raise AssertionError("accepted closed handle")
except ValueError:
    pass
with Counter("claude-opus-5-5") as c:
    assert c.pdf(fixtures / "two-pages.pdf")["pages"] == 2
    p = {
        "model": "claude-opus-5-5",
        "method": c.text("")["method"],
        "observed_tokens": 5,
        "proxy_tokens": 2,
    }
    assert c.text("hello", p)["tokens"] == 3
try:
    Counter("missing-model")
    raise AssertionError("accepted invalid ID")
except ValueError:
    pass
print("Python native binding passed")
