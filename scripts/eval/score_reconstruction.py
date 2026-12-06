"""Score the native counter on recorded single-user count_tokens responses."""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from lexcount import Counter


def independent_cases(repo):
    report = json.loads(
        (repo / "results/verification-counts-only-2026-10-12.json").read_text()
    )
    frames = {
        "gpt-6-astra": 6,
        "gpt-6-sol": 6,
        "gpt-6-luna": 6,
        "claude-opus-4-6": 7,
        "claude-opus-4-7": 11,
        "claude-opus-4-8": 6,
        "claude-fable-5": 6,
        "claude-opus-5": 6,
        "claude-fable-5-1": 8,
        "claude-opus-5-5": 8,
    }
    for row in report["cases"]:
        text = (repo / "fixtures" / row["case"]).read_text(encoding="utf8")
        data = row["controlled_text"]
        assert len(text.encode()) == data["bytes_utf8"]
        for model, frame in frames.items():
            result = data["counts"][model]
            assert result["error"] is None
            yield "independent", model, text, result["tokens"] - frame


def atlas_cases(path):
    import pyarrow.parquet as pq
    from llm_tokens_atlas.format_wrappers import wrap

    rows = pq.read_table(
        path, filters=[("provider", "in", ["anthropic", "google", "cohere"])]
    ).to_pylist()
    for row in rows:
        assert (
            row["model"] in ("gemini-2.5-pro", "claude-opus-4-8", "command-a-03-2025")
            and row["is_oracle"]
            and row["empirical_source"] == "api"
        )
        yield (
            "atlas",
            row["model"],
            wrap(row["text"], row["format"]),
            row["empirical_count"] - (6 if row["provider"] == "anthropic" else 0),
        )


def cases(ctok, tokwc):
    for name, key in (("rosetta_holdout", "id"), ("multipl_e", "lang"), ("udhr", "f")):
        root = ctok / "tests" / "fixtures"
        counts = json.loads((root / f"{name}_counts.json").read_text())
        with gzip.open(root / f"{name}.jsonl.gz", "rt", encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                for family, frame in (("v3", 7), ("v4.7", 11)):
                    info = counts[family]
                    yield (
                        name,
                        info["model"],
                        row["text"],
                        info["counts"][row[key]] - frame,
                    )
    frames = {
        "claude-opus-4-7": 11,
        "claude-opus-4-8": 6,
        "claude-sonnet-5": 6,
        "claude-opus-5": 6,
        "claude-fable-5": 6,
        "claude-fable-5-1": 8,
        "claude-opus-5-5": 8,
        "claude-sonnet-5-5": 8,
    }
    for line in (tokwc / "tests/fixtures/claude_api.jsonl").read_text().splitlines():
        row = json.loads(line)
        for model, count in row["counts"].items():
            yield "tokwc", model, row["text"], count - frames[model]


def summarize(rows):
    errors = sorted(abs(pred - actual) for actual, pred, base in rows)
    total = sum(actual for actual, pred, base in rows)
    return {
        "n": len(rows),
        "exact": errors.count(0),
        "p95_abs": errors[math.ceil(0.95 * len(rows)) - 1],
        "max_abs": errors[-1],
        "wape": sum(errors) / total,
        "baseline_wape": sum(abs(actual - base) for actual, pred, base in rows) / total,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ctok", type=Path)
    parser.add_argument("tokwc", type=Path)
    parser.add_argument("--independent", type=Path)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    from itertools import chain

    datasets = [cases(args.ctok, args.tokwc)]
    if args.independent:
        datasets.append(independent_cases(args.independent))
    if args.atlas:
        datasets.append(atlas_cases(args.atlas))
    counters = {}
    groups = defaultdict(list)
    with Counter("gpt-4o") as baseline:
        for group, model, text, actual in chain.from_iterable(datasets):
            if model not in counters:
                counters[model] = Counter(model, cache=args.cache)
            groups[group, model].append(
                (
                    actual,
                    counters[model].text(text)["tokens"],
                    baseline.text(text)["tokens"],
                )
            )
    for (group, model), rows in groups.items():
        print(group, model, json.dumps(summarize(rows)))


if __name__ == "__main__":
    main()
