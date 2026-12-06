"""Verify attributed public comparison summaries against their cached source records."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def verify(summary, record):
    target, control = (record["models"][summary[key]] for key in ("target", "control"))
    if (target["measured_at"], control["measured_at"]) != (
        summary["target_date"],
        summary["control_date"],
    ):
        raise ValueError("The upstream measurement dates changed")
    probes = record["strings"]
    if len(probes) != 50 or len(set(probes)) != 50:
        raise ValueError("Expected 50 distinct public probe labels")
    pairs = []
    for key in sorted(probes):
        if key in target["corrupt"] or key in control["corrupt"]:
            continue
        a, b = target["counts"].get(key), control["counts"].get(key)
        if type(a) is int and type(b) is int:
            pairs.append([key, a, b])
    digest = hashlib.sha256(
        json.dumps(pairs, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        digest != summary["clean_pairs_sha256"]
        or sum(a == b for _, a, b in pairs) != summary["matched"]
        or len(probes) - len(pairs) != summary["of_50_excluded"]
    ):
        raise ValueError("Public comparison differs from the reviewed evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing comparison records"
    )
    args = parser.parse_args()
    routes = json.loads((ROOT / "docs/evidence/hosted-comparisons.json").read_bytes())["routes"]
    for model, summary in routes.items():
        path = args.sources / f"{model}.json"
        if args.fetch and not path.exists():
            data = subprocess.check_output(
                ["curl", "-fsSL", "--max-time", "30", summary["source"]]
            )
            verify(summary, json.loads(data))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        else:
            verify(summary, json.loads(path.read_bytes()))
    print(f"Verified {len(routes)} route comparisons")


if __name__ == "__main__":
    main()
