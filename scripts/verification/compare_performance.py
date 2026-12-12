"""Paired measurements of two local release libraries using the same Python binding."""

import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import platform
import statistics
import time

from common import ROOT, require, sha, write


def workloads():
    mixed = "English Ελληνικά 日本語 👨🏽‍💻 print(123)   watch  ▁ X\n" * 1000
    code = (ROOT / "src/lib.rs").read_text()[:77000]
    data = (ROOT / "data/models.json").read_text()[:77000]
    for model in ("gpt-4o", "Qwen/Qwen3-8B", "qwen-max"):
        yield model, "short", "Summarize this document. 数字: ①②③", 300
        yield model, "mixed", mixed, 3
        yield model, "concurrent", mixed, 1
        yield model, "code", code, 3
        yield model, "json", data, 3
    # Keep the original code row comparable and separate file-specific
    # effects from a repeatable change in the Qwen Max scanning path.
    for name in ("audio.rs", "media.rs", "budget.rs", "backends/bpe.rs", "main.rs"):
        yield "qwen-max", f"code/{name}", (ROOT / "src" / name).read_text()[:77000], 3
    yield "qwen-max", "ascii", "very long 1234\n" * 40000, 2
    yield "qwen-max", "fits", "hello world " * 50000, 15
    yield "Qwen/Qwen3-8B", "fits", "hello world " * 50000 + "é", 15
    yield "claude-opus-5-5", "mixed", mixed, 3
    for model in ("gpt-4o", "claude-opus-5-5"):
        yield model, "sample", mixed * 20, 5


def summarize(pairs):
    # Ratios within a round reduce bias from changes in load between rounds.
    changes = [
        100 * (statistics.median(b) / statistics.median(a) - 1) for a, b in pairs
    ]
    delta = statistics.median(changes)
    sides = [[x for group in side for x in group] for side in zip(*pairs)]
    return {
        "median_change_pct": round(delta, 2),
        "round_changes_pct": [round(x, 2) for x in changes],
        "investigate": sum(x > 3 for x in changes) * 4 >= 3 * len(changes),
        "median_ns": [int(statistics.median(xs)) for xs in sides],
        "p95_ns": [
            statistics.quantiles(xs, n=100, method="inclusive")[94] for xs in sides
        ],
    }


def measure(counters, label, text, loops, rounds, pool):
    def operation(c):
        if label == "fits":
            return c.fits(text, 3)
        if label == "concurrent":
            return [r["tokens"] for r in pool.map(c.text, [text] * 8)]
        if label == "sample":
            return c.estimate_sampled(text)["tokens"]
        return c.text(text)["tokens"]

    full = [c.text(text) for c in counters]
    require(full[0] == full[1], f"full count or fidelity changed on {label}: {full}")
    answers = [operation(c) for c in counters]
    if label == "concurrent":
        require(answers == [[full[0]["tokens"]] * 8] * 2, "concurrent count mismatch")
    if label == "fits":
        require(answers == [False, False], f"budget result changed: {answers}")
    pairs = []
    for r in range(rounds):
        timings = [[], []]
        for trial in range(12):
            first = (trial + r) % 2
            for side in (first, 1 - first):
                c = counters[side]
                start = time.perf_counter_ns()
                for _ in range(loops):
                    operation(c)
                timings[side].append((time.perf_counter_ns() - start) // loops)
        pairs.append(timings)
    raw = text.encode()
    return {
        "case": label,
        "utf8_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "loops": loops,
        "full": full[0],
        "answers": answers,
        "trials_ns": pairs,
        **summarize(pairs),
    }


def main():
    from lexcount import Counter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "target/verification/assets"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "target/paired.json")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    require(args.rounds >= 3, "use at least three rounds")
    libs = [args.baseline.resolve(), args.candidate.resolve()]
    rows = []
    for model, label, text, loops in workloads():
        with ExitStack() as stack:
            counters = [
                stack.enter_context(
                    Counter(
                        model,
                        library=str(lib),
                        cache=str(args.cache),
                        exact_text=model in ("gpt-4o", "Qwen/Qwen3-8B"),
                    )
                )
                for lib in libs
            ]
            if model == "qwen-max":
                require(
                    counters[1].text("hello")["method"].startswith("tiktoken:"),
                    "provision qwen-max first",
                )
            pool = (
                stack.enter_context(ThreadPoolExecutor(4))
                if label == "concurrent"
                else None
            )
            row = measure(counters, label, text, loops, args.rounds, pool)
            print(
                model,
                label,
                f"{row['median_change_pct']:+.2f}%",
                "investigate" if row["investigate"] else "",
            )
            rows.append({"model": model, **row})
    write(
        args.output,
        {
            "host": platform.platform(),
            "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "default"),
            "library_sha256": list(map(sha, libs)),
            "rows": rows,
            "scope": "baseline then candidate, warmed Python binding, per-operation batch averages in ns, concurrent runs 8 calls on 4 clients",
        },
    )


if __name__ == "__main__":
    main()
