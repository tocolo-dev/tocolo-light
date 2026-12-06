"""Score text-only first requests from a pinned public Tokenwaster benchmark archive."""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median_low
from urllib.request import urlopen

from score_public_usage import ROOT, Counter, held_out, summary

REVISION = "0edab2520244ef34e1572959d0b3c1be335a46a4"
BASE = f"https://raw.githubusercontent.com/tokenwaster/llm-testing-public/{REVISION}"
ROUTES = {
    "mistral-large-4-0": "mistral-large-4",
    "nemotron-3-ultra-550b-a55b-free": "nvidia/nemotron-3-ultra-550b-a55b",
}


def read_trace_receipt(source, directory, fetch):
    name, digest = source
    path = directory / name
    if fetch and not path.exists():
        with urlopen(f"{BASE}/{name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Invalid downloaded trace {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid trace {name}")
    events = [json.loads(line) for line in data.splitlines() if line.strip()]
    request, response = next(
        (a, b)
        for a, b in itertools.pairwise(events)
        if a.get("event") == "request" and a["attempt"] == 1
    )
    messages = request["messages"]
    count = response.get("tokens_in")
    assert response["event"] == "response" and type(count) is int and count > 0
    assert [m["role"] for m in messages] == ["user"] and isinstance(
        messages[0]["content"], str
    )
    assert response["served_by"]
    route = name.split("/")[2]
    return ROUTES.get(route, route), messages[0]["content"], count, response["served_by"]


def read_trace(source, directory, fetch):
    model, text, count, _ = read_trace_receipt(source, directory, fetch)
    return model, text, count


def score(prediction, actual, shared):
    train = [t for t in actual if not held_out(t)]
    test = [t for t in actual if held_out(t)]
    # Median minimizes training absolute error, with the lower median breaking ties.
    offset = median_low([actual[t] - prediction[t] for t in train])
    residual = {t: prediction[t] + offset - actual[t] for t in actual}
    return {
        "fixed_context": offset,
        "training": summary(residual, actual, train),
        "holdout": summary(residual, actual, test),
        "shared_holdout": summary(residual, actual, [t for t in test if t in shared]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((ROOT / "tests/fixtures/trace_sources.json").read_bytes())
    records = defaultdict(dict)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for model, text, count in pool.map(
            lambda row: read_trace(row, args.sources, args.fetch), manifest.items()
        ):
            if records[model].setdefault(text, count) != count:
                raise ValueError(f"Conflicting counts for {model}")
    shared = set.intersection(*(set(texts) for texts in records.values()))
    result = {
        "archive_revision": REVISION,
        "shared_distinct_user_prompts": len(shared),
        "models": {},
    }
    with Counter("gpt-4o") as baseline:
        for model, actual in sorted(records.items()):
            with Counter(model, cache=args.cache) as c:
                method = c.text("")["method"]
                if "missing_asset" in method:
                    raise ValueError(f"Provision {model}")
                result["models"][model] = {
                    "unique_inputs": len(actual),
                    "method": method,
                    "native": score(
                        {t: c.text(t)["tokens"] for t in actual}, actual, shared
                    ),
                    "baseline": score(
                        {t: baseline.text(t)["tokens"] for t in actual}, actual, shared
                    ),
                }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
