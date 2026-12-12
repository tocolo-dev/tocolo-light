"""Measure complete-document revisions with an installed Lexcount wheel."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def compare(counter, revisions, rounds, cold):
    # Alternate path order. Make fresh Python strings outside the timed region
    # to include encoding at the boundary without measuring UTF-8 decoding.
    expected = [counter.text(text) for text in revisions]
    raw = [s.encode() for s in revisions]
    samples = [[], []]
    for index in range(rounds + 1):
        for position in (index % 2, 1 - index % 2):
            method = (counter.text, counter.recount)[position]
            counter.recount("")
            if not cold:
                counter.recount(revisions[0])
            elapsed = []
            for data, want in zip(raw[1:], expected[1:], strict=True):
                text = data.decode()
                start = time.perf_counter_ns()
                got = method(text)
                elapsed.append(time.perf_counter_ns() - start)
                if got != want:
                    raise ValueError(f"count mismatch: {got} != {want}")
            if index:
                samples[position].append(statistics.median(elapsed))
    full, incremental = map(statistics.median, samples)
    return {
        "full_us": round(full / 1000, 2),
        "recount_us": round(incremental / 1000, 2),
        "speedup": round(full / incremental, 2),
        "round_medians_ns": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--cache", default=os.environ.get("LEXCOUNT_TEST_CACHE"))
    parser.add_argument("--document", type=Path, default=ROOT / "src/lib.rs")
    args = parser.parse_args()
    if args.rounds < 3:
        parser.error("use at least three rounds")
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    from lexcount import Counter

    text = args.document.read_bytes().decode()
    if not text:
        parser.error("empty document")
    mid = len(text) // 2
    edits = ["A", "Asia", "한글", "a\u0301", " 🚲", "\r\n", "1234", ""]
    scenarios = {
        "first": [text, text],
        "same": [text, text],
        "middle": [text] + [text[:mid] + e + text[mid:] for e in edits],
        "append": [text] + [text + e for e in edits],
    }
    models = {}
    for model in args.model or ["gpt-4o"]:
        with Counter(model, cache=args.cache) as counter:
            result = counter.text(text)
            models[model] = {
                "count": result,
                "accelerated": counter.accelerated,
                "scenarios": {
                    name: compare(counter, revisions, args.rounds, name == "first")
                    for name, revisions in scenarios.items()
                },
            }
    print(
        json.dumps(
            {
                "document_bytes": len(text.encode()),
                "document_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "models": models,
                "platform": platform.platform(),
                "python": platform.python_version(),
                "rayon_threads": os.environ["RAYON_NUM_THREADS"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
