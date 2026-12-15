"""Paired measurements of two local release libraries using the same Python binding."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from common import ROOT, check_benchmark_method, read, require, sha, write

# One representative ID can exercise a tokenizer shared by many routes.
# Keep format and method checks next to the workloads so a missing artifact
# cannot silently turn a tokenizer measurement into a proxy measurement.
QWEN4 = "Qwen/Qwen4-35B-A3B"
QWEN38 = "Qwen/Qwen3.8-27B"
OPUS = "claude-opus-5-5"
ENGINES = {
    "gpt-4o": "Ranked BPE (o200k_base)",
    QWEN4: "Ranked BPE (Qwen4)",
    QWEN38: "ByteLevel BPE",
    "qwen4-max": "Ranked BPE (Qwen4, inferred)",
    "qwen3.8-flash": "ByteLevel BPE (reference)",
    OPUS: "Claude reconstruction",
    "claude-sonnet-5-5": "Claude reconstruction",
    "claude-haiku-5-5": "Claude reconstruction",
    "claude-fable-5-2": "Claude reconstruction",
}
HISTORICAL = {
    "Qwen/Qwen3-8B": "ByteLevel BPE",
    "qwen-max": "Qwen2.5-Max · DashScope tokenizer (ranked BPE)",
}
EXTENDED = {
    "text-embedding-3-small": "Ranked BPE (cl100k_base)",
    "BAAI/bge-large-en-v1.5": "WordPiece",
    "intfloat/multilingual-e5-base": "Unigram",
    "Qwen/Qwen3-Embedding-0.6B": "ByteLevel BPE",
    "nvidia/parakeet-tdt-0.6b-v3": "Metaspace BPE",
    "nvidia/parakeet-tdt-0.6b-v2": "SentencePiece",
    "gemini-embedding-2": "SentencePiece",
}


def machine():
    cpu = platform.processor()
    info = Path("/proc/cpuinfo")
    if platform.system() == "Darwin":
        brand = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            check=False,
            capture_output=True,
            text=True,
        )
        cpu = brand.stdout.strip() or cpu
    elif info.is_file():
        for line in info.read_text(errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key.strip() in ("model name", "Hardware", "CPU part"):
                cpu = value.strip()
                break
    return {
        "architecture": platform.machine(),
        "processor": cpu,
        "logical_cpus": os.cpu_count(),
        "available_cpus": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count(),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "clock_resolution_ns": time.get_clock_info("perf_counter").resolution * 1e9,
    }


def workloads(extended=False):
    mixed = "English Ελληνικά 日本語 👨🏽‍💻 print(123)   watch  ▁ X\n" * 1000
    code = (ROOT / "src/lib.rs").read_text()[:77000]
    data = (ROOT / "data/models.json").read_text()[:77000]
    short = "Summarize this document. 数字: ①②③"
    if extended:
        for model in ENGINES | EXTENDED | HISTORICAL:
            # Includes client dispatch, validation and the C call. No BPE work.
            yield model, "empty-scalar", "", 500
        passage = (ROOT / "docs/i18n/README.ko.md").read_text(encoding="utf-8")[:3500]
        # About 330 KiB with unequal work per partition at four and eight workers.
        multilingual = "\n".join((passage, code[:512], mixed[:512]))
        multilingual *= 1 + (320 * 1024) // len(multilingual.encode())
        for model in ("gpt-4o", QWEN4, "text-embedding-3-small"):
            yield model, "long-multilingual", multilingual, 1
        for model in EXTENDED:
            yield (
                model,
                "query",
                "How do I count tokens? 토큰 수를 계산하는 방법은?",
                80,
            )
            yield model, "document", passage, 3
        for model in ("gpt-4o", QWEN4, "qwen-max"):
            yield (
                model,
                "common-words",
                "the quick brown fox jumps over the lazy dog " * 1200,
                3,
            )
        for model in HISTORICAL:
            yield model, "mixed", mixed, 3
        yield "Qwen/Qwen3-8B", "fits", "hello world " * 50000 + "é", 15
    for model in ("gpt-4o", QWEN4, QWEN38, OPUS):
        yield model, "short", short, 300
        yield model, "mixed", mixed, 3
        yield model, "concurrent", mixed, 1
        yield model, "code", code, 3
        yield model, "json", data, 3
    # Check framing on the routed IDs as well as raw checkpoint throughput.
    for model in ("qwen4-max", "qwen3.8-flash", "claude-haiku-5-5", "claude-fable-5-2"):
        yield model, "user-message", short, 100
    # Detailed single-user counting should tokenize long content only once.
    yield (
        OPUS,
        "messages",
        json.dumps(
            {"messages": [{"role": "user", "content": code}]}, ensure_ascii=False
        ),
        2,
    )
    yield (
        "claude-sonnet-5-5",
        "messages",
        json.dumps(
            {
                "system": "Answer in the language of the last message.",
                "messages": [
                    {"role": "user", "content": "Find the invoice."},
                    {"role": "assistant", "content": "Which month?"},
                    {"role": "user", "content": "지난달 결제 내역을 알려 주세요."},
                ],
            },
            ensure_ascii=False,
        ),
        50,
    )
    yield QWEN4, "ascii", "very long 1234\n" * 40000, 2
    yield QWEN4, "fits", "hello world " * 50000, 15
    yield QWEN38, "fits", "hello world " * 50000 + "é", 15
    for model in ("gpt-4o", OPUS):
        yield model, "sample", mixed * 20, 5


def summarize(pairs):
    # Ratios within a round reduce bias from changes in load between rounds.
    changes = [
        100 * (statistics.median(b) / statistics.median(a) - 1) for a, b in pairs
    ]
    # The advisory threshold is strictly above 3%. A floating ratio
    # such as 103 / 100 - 1 can otherwise flag exactly 3%.
    slower = sum(
        statistics.median(b) * 100 > statistics.median(a) * 103 for a, b in pairs
    )
    delta = statistics.median(changes)
    sides = [[x for group in side for x in group] for side in zip(*pairs)]
    return {
        "median_change_pct": round(delta, 2),
        "round_changes_pct": [round(x, 2) for x in changes],
        "investigate": slower * 4 >= 3 * len(changes),
        "median_ns": [int(statistics.median(xs)) for xs in sides],
        "p95_ns": [
            statistics.quantiles(xs, n=100, method="inclusive")[94] for xs in sides
        ],
    }


def measure(counters, label, text, loops, rounds, pool):
    request = json.loads(text) if label == "messages" else None

    def operation(c):
        if label == "user-message":
            return c.user_message(text)
        if label == "messages":
            return c.anthropic_messages_detailed(request)
        if label == "empty-scalar":
            return c.text_tokens(text)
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
    require(answers[0] == answers[1], f"operation changed on {label}: {answers}")
    if label == "empty-scalar":
        require(
            answers[0] == full[0]["tokens"], "integer-only and metadata counts differ"
        )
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
                    value = operation(c)
                elapsed = time.perf_counter_ns() - start
                require(value == answers[side], f"unstable answer on {label}")
                timings[side].append(elapsed // loops)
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


def startup(libs, cache, engines, reverse):
    rows = {}
    for model in engines:
        columns = []
        for lib in reversed(libs) if reverse else libs:
            raw = subprocess.check_output(
                [
                    sys.executable,
                    Path(__file__).with_name("process_startup.py"),
                    lib,
                    cache,
                    model,
                ]
            )
            columns.append(json.loads(raw))
        if reverse:
            columns.reverse()
        require(
            columns[0]["count"] == columns[1]["count"], f"first call changed on {model}"
        )
        rows[model] = columns
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Include embedding and speech tokenizers, and overhead controls.",
    )
    parser.add_argument(
        "--list-assets",
        action="store_true",
        help="Print IDs requiring provisioned artifacts and exit.",
    )
    parser.add_argument(
        "--candidate-first",
        action="store_true",
        help="Reverse library loading order, keeping baseline as column zero.",
    )
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "target/verification/assets"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "target/paired.json")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--startup",
        action="store_true",
        help="Also record first use and peak process RSS in fresh interpreters on Linux or macOS.",
    )
    args = parser.parse_args()
    if args.startup and sys.platform not in ("linux", "darwin"):
        parser.error("--startup requires Linux or macOS")
    engines = ENGINES | EXTENDED | HISTORICAL if args.extended else ENGINES
    models = {r["id"]: r for r in read(ROOT / "data/models.json")}
    pins = read(ROOT / "data/artifacts.json")
    if args.list_assets:
        seen = set()
        for name in engines:
            repo = models[name].get("artifact")
            if repo and pins[repo]["sha256"] not in seen:
                print(name)
                seen.add(pins[repo]["sha256"])
        return
    if not args.baseline or not args.candidate:
        parser.error("supply both release libraries")
    from tocolo import Counter

    require(args.rounds >= 3, "use at least three rounds")
    libs = [args.baseline.resolve(), args.candidate.resolve()]
    digests = list(map(sha, libs))
    initial = (
        startup(libs, args.cache, engines, args.candidate_first) if args.startup else {}
    )
    rows = []
    for model, label, text, loops in workloads(args.extended):
        record = models[model]
        with ExitStack() as stack:
            counters = [
                stack.enter_context(
                    Counter(
                        model,
                        library=str(lib),
                        cache=str(args.cache),
                        exact_text=record["backend"]
                        in ("artifact", "cl100k_base", "o200k_base"),
                    )
                )
                for lib in (reversed(libs) if args.candidate_first else libs)
            ]
            if args.candidate_first:
                counters.reverse()
            if repo := record.get("artifact"):
                digest = pins[repo]["sha256"]
                for counter in counters:
                    check_benchmark_method(
                        model, counter.text("hello")["method"], digest
                    )
            pool = (
                stack.enter_context(ThreadPoolExecutor(4))
                if label == "concurrent"
                else None
            )
            row = measure(counters, label, text, loops, args.rounds, pool)
            print(
                model,
                engines[model],
                label,
                f"{row['median_change_pct']:+.2f}%",
                "investigate" if row["investigate"] else "",
            )
            rows.append(
                {
                    "model": model,
                    "engine": engines[model],
                    "task": record["task"],
                    **row,
                }
            )
    require(
        digests == list(map(sha, libs)), "release library changed during benchmarking"
    )
    write(
        args.output,
        {
            "host": platform.platform(),
            "machine": machine(),
            "candidate_loaded_first": args.candidate_first,
            "extended": args.extended,
            "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "default"),
            "library_sha256": digests,
            "rows": rows,
            "startup": initial,
            "scope": "columns [baseline, candidate], warmed ctypes calls, per-operation batch averages in ns, concurrent runs 8 calls on 4 clients",
            "rounds": args.rounds,
        },
    )


if __name__ == "__main__":
    main()
