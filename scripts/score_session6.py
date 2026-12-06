"""Compare changes in public single-user request totals on the same prompts."""

import argparse
import csv
import hashlib
import json
import re
from itertools import combinations
from pathlib import Path

from score_hosted_probes import load_source
from score_public_usage import Counter

REV = "c6bc03ff1965782a87e73797431ce9c40ade29e9"
BASE = f"https://raw.githubusercontent.com/victorsalmon/LLM-bench-data/{REV}"
ANCHOR = "one-word"
ROUTES = {
    "amazon/nova-pro-v1": "amazon.nova-pro-v1:0",
    "x-ai/grok-4.5": "grok-4.5",
}


def source(args, path, sha):
    raw = load_source(args.sources / Path(path).name, f"{BASE}/{path}", args.fetch)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Unexpected study source {path}")
    return raw.decode("utf-8-sig")


def differences(counts, observed):
    error = {
        key: (counts[key] - counts[ANCHOR]) - (observed[key] - observed[ANCHOR])
        for key in observed
        if key != ANCHOR
    }
    offsets = [counts[key] - observed[key] for key in observed]
    pair_errors = [abs(a - b) for a, b in combinations(offsets, 2)]
    return {
        "all_pairs": {
            "pairs": len(pair_errors),
            "exact": pair_errors.count(0),
            "absolute_error_sum": sum(pair_errors),
        },
        "cases": len(error),
        "exact": sum(e == 0 for e in error.values()),
        "absolute_error_sum": sum(abs(e) for e in error.values()),
        "signed_errors": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    runner = source(
        args,
        "scripts/run-output-experiment.ps1",
        "9e258cf42102b79ba14916500cac8e70dab57a558cb00a44fe53b29a93007183",
    )
    # Parse the pinned PowerShell string literals without evaluating the runner.
    tasks = {
        key: value.replace("`$", "$")
        for key, value in re.findall(
            r'@\{ id = "([\w-]+)";\s+prompt = "([^"]*)";', runner
        )
    }
    rows = list(
        csv.DictReader(
            source(
                args,
                "data/output-experiment/session6-output-verbosity.csv",
                "3c9b6861b88768bbc68215be073cc4e31316ba43736331a1c900aeb39bb878ef",
            ).splitlines()
        )
    )
    # Use only tasks with a positive completion from every selected route.
    routes = [*ROUTES, "amazon/nova-premier-v1"]
    totals = {route: {} for route in routes}
    for row in rows:
        route = row["model_id"]
        if (
            route in totals
            and row["status"] == "success"
            and int(row["output_tokens"]) > 0
        ):
            key = row["task_id"]
            if key in totals[route]:
                raise ValueError(f"Duplicate {route}/{key}")
            totals[route][key] = int(row["prompt_tokens"])
    common = [key for key in tasks if all(key in totals[route] for route in routes)]
    if len(tasks) != 16 or len(common) != 15:
        raise ValueError("Study task coverage changed")
    report = {
        "revision": REV,
        "anchor": ANCHOR,
        "excluded_tasks": sorted(set(tasks) - set(common)),
        "recorded_request_totals": {
            r: {k: totals[r][k] for k in common} for r in routes
        },
        "comparisons": {},
    }
    with Counter("gpt-4o") as generic:
        baseline = {key: generic.text(tasks[key])["tokens"] for key in common}
    for route, model in ROUTES.items():
        with Counter(model, cache=args.cache) as native:
            local = {key: native.text(tasks[key])["tokens"] for key in common}
            method = native.text("")["method"]
        if "missing_asset" in method:
            raise ValueError(f"Provision {model}")
        observed = report["recorded_request_totals"][route]
        report["comparisons"][route] = {
            "method": method,
            "local": differences(local, observed),
            "generic": differences(baseline, observed),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
