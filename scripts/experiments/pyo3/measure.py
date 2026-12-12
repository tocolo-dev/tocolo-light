import ctypes
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import lexcount
import lexpyprobe

MODEL = "gpt-4o"
CASES = [
    "",
    "hello world",
    "안녕하세요",
    "a\0b",
    "今日は",
    "👨🏽‍💻",
    "e\u0301",
    "<|endoftext|>",
]
LINE = "def area(x): return x * x   한글 日本語 中文 👨🏽‍💻\n"
SHORT = "hello world"
BATCH = CASES * 4
MEDIUM = LINE * 64
LONG = LINE * 1024


def check_error(fn, error):
    try:
        fn()
    except error:
        return
    raise AssertionError(f"expected {error}")


def measure(label, methods, arg, n, fresh=False):
    first = methods[0][1](arg)
    for name, fn in methods:
        assert first == fn(arg)
    raw = arg.encode() if fresh else None
    for r in range(-2, 12):
        for i in range(len(methods)):
            name, call = methods[(i + r) % len(methods)]
            # Fresh independent strings prevent earlier calls warming CPython's UTF-8 cache.
            inputs = [raw.decode() for j in range(n)] if fresh else [arg] * n
            start = time.perf_counter_ns()
            for value in inputs:
                ans = call(value)
            elapsed = time.perf_counter_ns() - start
            assert ans == first
            if r >= 0:
                print(label, name, r, elapsed / n)


def check(factory):
    check_error(lambda: factory("invalid-model"), ValueError)
    c = factory(MODEL)
    assert c.text_tokens("hello world") == 2
    assert c.text_batch(iter(BATCH)) == [c.text_tokens(s) for s in BATCH]
    assert c.text_batch([]) == []
    for bad in ["str", b"bytes", bytearray(), [0], [None]]:
        check_error(lambda bad=bad: c.text_batch(bad), TypeError)
    for bad in [b"hello", 2, None]:
        check_error(lambda bad=bad: c.text_tokens(bad), TypeError)
    for bad in ["hello\ud800", "\udfff"]:
        check_error(lambda bad=bad: c.text_tokens(bad), UnicodeEncodeError)
        check_error(lambda bad=bad: c.text_batch(["x", bad]), UnicodeEncodeError)

    # A conversion may close the counter before the actual native call.
    def reentrant():
        yield "x"
        c.close()
        yield "y"

    check_error(lambda: c.text_batch(reentrant()), ValueError)
    c.close()
    check_error(lambda: c.text_tokens("x"), ValueError)
    check_error(lambda: c.text_batch([]), ValueError)
    with ThreadPoolExecutor(4) as pool:
        for _ in range(8):
            a = factory(MODEL)
            barrier = Barrier(4)
            expected = a.text_tokens(MEDIUM)

            def reader(barrier=barrier, a=a, expected=expected):
                barrier.wait()
                for j in range(32):
                    try:
                        assert a.text_tokens(MEDIUM) == expected
                    except ValueError as exc:
                        assert "closed" in str(exc)
                        return

            readers = [pool.submit(reader) for _ in range(3)]
            barrier.wait()
            time.sleep(0.0001)
            a.close()
            for f in readers:
                f.result()
            check_error(lambda a=a: a.text_tokens("x"), ValueError)


def direct(model):
    return lexcount.Counter(model, exact_text=True)


a = direct(MODEL)
b = lexpyprobe.Probe(MODEL)
assert a._lib._handle == ctypes.CDLL(lexpyprobe.__file__)._handle
for text in CASES + [LONG]:
    assert a.text_tokens(text) == b.text_tokens(text) == b.held(text)
    assert a.text(text) == b.text(text)
assert a.text_batch(BATCH) == b.text_batch(BATCH)
if "--check" in sys.argv:
    check(direct)
    check(lexpyprobe.Probe)
    print("PASS", sys.version.split()[0], lexpyprobe.__file__)
else:
    funcs = [("ctypes", a.text_tokens), ("pyo3", b.text_tokens), ("held", b.held)]
    measure("short", funcs, SHORT, 25_000)
    measure("fresh", funcs, "한글 👨🏽‍💻", 5_000, True)
    measure("record", [("ctypes", a.text), ("pyo3", b.text)], SHORT, 15_000)
    measure("batch", [("ctypes", a.text_batch), ("pyo3", b.text_batch)], BATCH, 1000)
    measure("medium", funcs, MEDIUM, 250)
    measure("long", funcs, LONG, 20)
a.close()
b.close()
