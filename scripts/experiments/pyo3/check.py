"""Validate more than the timed cases and compare concurrent throughput."""

import ctypes
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter_ns

import lexcount
import lexpyprobe

r = random.Random(32233)
parts = [
    "",
    " ",
    "\t",
    "\r\n",
    "\0",
    "A\u0301",
    "😀",
    "🇯🇵",
    "A",
    "한",
    "글",
    "꧁",
    "量",
    "नमस्ते",
    "ب",
    "тест",
    "<|endoftext|>",
    "<|im_start|>",
    "\U0010ffff",
    "./a.py",
    "123",
    "\u200d",
    "👩🏽‍💻",
]
rows = ["".join(r.choices(parts, k=r.randrange(0, 120))) for _ in range(1024)]


class Sub(str):
    def encode(self, *args, **kwargs):
        raise AssertionError("called untrusted encode")


rows.append(Sub("👩🏽‍💻"))
for model in ("gpt-4o", "text-embedding-3-small"):
    a = lexcount.Counter(model, exact_text=True)
    b = lexpyprobe.Probe(model)
    assert a._lib._handle == ctypes.CDLL(lexpyprobe.__file__)._handle
    expected = a.text_batch(rows)
    assert expected == b.text_batch(iter(rows))
    for s, n in zip(rows, expected):
        assert n == a.text_tokens(s) == b.text_tokens(s) == b.held(s)
        assert a.text(s) == b.text(s)
    print(model, len(rows), "scalar, metadata, batch match")
    a.close()
    b.close()

sample = "def area(x): return x * x   한글 日本語 中文 👨🏽‍💻\n" * 1024
p = lexpyprobe.Probe("gpt-4o")
q = lexcount.Counter("gpt-4o", exact_text=True)
n = p.text_tokens(sample)
assert n == q.text_tokens(sample)


def repeat(call):
    total = 0
    for _ in range(20):
        total += call(sample)
    return total


times = defaultdict(list)
with ThreadPoolExecutor(max_workers=4) as pool:
    methods = [("ctypes", q.text_tokens), ("pyo3", p.text_tokens), ("held", p.held)]
    for i in range(-1, 5):
        for tag, method in methods[i % 3 :] + methods[: i % 3]:
            start = perf_counter_ns()
            out = list(pool.map(repeat, [method] * 4))
            elapsed = (perf_counter_ns() - start) / 1_000_000
            assert out == [20 * n] * 4
            if i >= 0:
                times[tag].append(elapsed)
for tag, rows in times.items():
    print(tag, "4 Python workers * 20 calls", round(median(rows), 2), "ms")
p.close()
q.close()
