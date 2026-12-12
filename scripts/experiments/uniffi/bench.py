"""Run against one combined library. Report warmed nanoseconds per call."""

import gc
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns

import lexprobe
from lexcount import Counter

if not __debug__:
    raise RuntimeError("This experiment requires Python assertions")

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


def measure(name, arg, iterations, methods):
    # Rotate first position. Two untimed rounds warm each call path.
    for r in range(-2, 12):
        for i in range(len(methods)):
            binding, call = methods[(i + r) % len(methods)]
            start = perf_counter_ns()
            for _ in range(iterations):
                call(arg)
            elapsed = perf_counter_ns() - start
            if r >= 0:
                print("python", name, binding, r, elapsed / iterations)


def check_and_measure():
    with Counter(MODEL, exact_text=True) as direct:
        adapter = lexprobe.Probe(MODEL)
        assert direct._lib._handle == lexprobe._UniffiLib._handle
        assert direct.text_tokens("hello world") == 2
        for call, arg in [
            (direct.text_tokens, "\ud800"),
            (direct.text_batch, ["ok", "\ud800"]),
        ]:
            try:
                call(arg)
            except UnicodeEncodeError:
                continue
            raise AssertionError("invalid Unicode accepted")

        batch = CASES * 4
        expected = [direct.text_tokens(s) for s in batch]
        assert direct.text_batch([]) == adapter.text_batch([]) == []
        assert direct.text_batch(batch) == adapter.text_batch(batch) == expected
        for s in CASES + [LINE * 64, LINE * 1024]:
            assert direct.text(s) == vars(adapter.text(s))
            count = direct.text_tokens(s)
            assert adapter.text_tokens(s) == adapter.bytes_tokens(s.encode()) == count

        def shared(_):
            assert direct.text_batch(batch) == adapter.text_batch(batch) == expected

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(shared, range(128)))

        for constructor in [
            lambda: Counter("invalid-model", exact_text=True),
            lambda: lexprobe.Probe("invalid-model"),
        ]:
            try:
                constructor()
            except (ValueError, lexprobe.CountError.Failed):
                continue
            raise AssertionError("unknown model accepted")

        for label, arg, n in [
            ("short", "hello world", 6000),
            ("medium", LINE * 64, 250),
            ("long", LINE * 1024, 20),
        ]:
            measure(
                label,
                arg,
                n,
                [
                    ("direct", direct.text_tokens),
                    ("generated", adapter.text_tokens),
                    ("borrowed", lambda s: adapter.bytes_tokens(s.encode())),
                ],
            )
        measure(
            "record",
            "hello world",
            3000,
            [
                ("direct", direct.text),
                ("generated", adapter.text),
            ],
        )
        measure(
            "batch",
            batch,
            800,
            [
                ("direct", direct.text_batch),
                ("generated", adapter.text_batch),
            ],
        )


def rejected_input(data):
    probe = lexprobe.Probe(MODEL)
    try:
        if isinstance(data, bytes):
            probe.bytes_tokens(data)
        elif isinstance(data, list):
            probe.text_batch(data)
        else:
            probe.text_tokens(data)
    except (UnicodeEncodeError, lexprobe.CountError.Failed):
        return
    raise AssertionError("invalid Unicode accepted")


check_and_measure()
gc.collect()
assert lexprobe.live_probes() == 0
for label, value in [
    ("invalid-bytes", b"\x80"),
    ("surrogate", "\ud800"),
    ("batch-surrogate", ["ok", "\ud800"]),
]:
    before = lexprobe.live_probes()
    rejected_input(value)
    gc.collect()
    print("# retained", label, lexprobe.live_probes() - before)
