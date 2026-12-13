"""Measure the installed ABI3 wheel against the same image via ctypes."""

import argparse
import json
import os
import platform
import statistics
import sys
from time import perf_counter_ns


def timed(method, values):
    start = perf_counter_ns()
    for value in values:
        result = method(value)
    return result, (perf_counter_ns() - start) / len(values)


def compare(clients, method, value, loops, rounds, *, fresh=False):
    functions = [getattr(c, method) for c in clients]
    raw = value.encode() if fresh else None
    expected = functions[0](value)
    samples = []
    for r in range(-2, rounds):
        elapsed = [0.0, 0.0]
        for i in (r % 2, 1 - r % 2):
            # New Unicode objects avoid reusing CPython's UTF-8 cache. Decoding
            # and constructing the workload are outside the timed section.
            values = [raw.decode() for _ in range(loops)] if fresh else [value] * loops
            result, elapsed[i] = timed(functions[i], values)
            if result != expected:
                raise ValueError(f"disagreement on {method}")
        if r >= 0:
            samples.append(elapsed)
    return {
        "median_ns": [statistics.median(v) for v in zip(*samples)],
        "median_speedup": statistics.median(a / b for a, b in samples),
        "trials_ns": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--model", default="gpt-4o")
    opts = parser.parse_args()
    if opts.rounds < 3:
        parser.error("at least three measured rounds required")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    from tocolo import Counter, _accelerated

    kwargs = {"cache": os.environ.get("TOCOLO_TEST_CACHE"), "exact_text": True}
    with (
        Counter(opts.model, library=_accelerated.__file__, **kwargs) as baseline,
        Counter(opts.model, **kwargs) as fast,
    ):
        if (
            baseline.accelerated
            or not fast.accelerated
            or baseline._lib._handle != fast._lib._handle
        ):
            raise ValueError("need both clients using one installed accelerated wheel")
        short = "hello world"
        rows = [
            "",
            short,
            "안녕하세요",
            "a\0b",
            "今日は",
            "👨🏽‍💻",
            "e\u0301",
            "<|endoftext|>",
        ] * 4
        line = "def area(x): return x * x   한글 日本語 中文 👨🏽‍💻\n"
        results = {}
        for label, method, text, loops in [
            ("short", "text_tokens", short, 25000),
            ("fresh", "text_tokens", "한글 👨🏽‍💻", 5000),
            ("metadata", "text", short, 15000),
            ("request", "count", {"op": "text", "text": short}, 5000),
            ("batch32", "text_batch", rows, 1000),
            ("medium", "text_tokens", line * 64, 250),
            ("long", "text_tokens", line * 1024, 20),
        ]:
            results[label] = compare(
                (baseline, fast),
                method,
                text,
                loops,
                opts.rounds,
                fresh=label == "fresh",
            )
        if opts.model == "gpt-4o":
            request = {"messages": [{"role": "user", "content": "안녕하세요 👨🏽‍💻"}]}
            results["chat"] = compare(
                (baseline, fast), "chat_detailed", request, 1000, opts.rounds
            )
    print(
        json.dumps(
            {
                "model": opts.model,
                "python": sys.version,
                "platform": platform.platform(),
                "rayon_threads": os.environ["RAYON_NUM_THREADS"],
                "clients": ["ctypes", "pyo3"],
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
