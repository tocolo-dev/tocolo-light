"""Offline diagnostic on a larger, frozen subset of ReqLLM's public recordings.

Run from a checkout with the verification environment. No network or credentials.
See docs/live-verification.md for selection criteria and interpretation.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from common import ROOT, read, require

MANIFEST = ROOT / "verification/public-usage.json"


def selection(manifest):
    cases = {}
    for name, group in manifest["groups"].items():
        for case in group["cases"]:
            path = f"{name}/{case}.json"
            require(path not in cases, f"duplicate recording: {path}")
            cases[path] = group
    return cases


def fingerprint(hashes):
    ordered = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(ordered).hexdigest()


def recordings(checkout, manifest):
    # Pin content independently of git metadata, tar format or compression.
    root = (checkout / "test/support/fixtures").resolve(strict=True)
    cases = selection(manifest)
    snapshots = {}
    hashes = {}
    for name in cases:
        path = (root / name).resolve(strict=True)
        require(
            path.is_relative_to(root)
            and path.is_file()
            and path.stat().st_size <= 1_000_000,
            f"invalid fixture file: {name}",
        )
        snapshots[name] = path.read_bytes()
        hashes[name] = hashlib.sha256(snapshots[name]).hexdigest()
    require(
        fingerprint(hashes) == manifest["files_sha256"],
        f"expected ReqLLM fixtures at {manifest['revision']}",
    )
    for name, raw in snapshots.items():
        pin = {
            "file": name,
            "url": f"https://github.com/agentjido/req_llm/blob/{manifest['revision']}/test/support/fixtures/{name}",
            "sha256": hashes[name],
            **cases[name],
        }
        yield pin, json.loads(raw)


def summarize(rows, previous=None):
    grouped = defaultdict(list)
    keys = set()
    for row in rows:
        key = row["provider"], row["endpoint"], row["model"], row["wire_sha256"]
        require(key not in keys, "duplicate request for the same model")
        keys.add(key)
        grouped[f"{row['provider']}/{row['endpoint']}"].append(row)

    summary = {}
    for name, group in sorted(grouped.items()):
        errors = [r["error"] for r in group]
        stats = {
            "cases": len(group),
            "models": len({r["model"] for r in group}),
            "matches": errors.count(0),
            "under": sum(x < 0 for x in errors),
            "min_error": min(errors),
            "max_error": max(errors),
            "mean_absolute_error": sum(map(abs, errors)) / len(errors),
        }
        if previous is not None:
            changes = [
                abs(r["error"]) - abs(previous[r["recording_sha256"]]) for r in group
            ]
            stats.update(
                improved=sum(x < 0 for x in changes),
                unchanged=changes.count(0),
                worsened=sum(x > 0 for x in changes),
            )
        summary[name] = stats
    return summary


def compare(rows, baseline):
    prior = {r["recording_sha256"]: r for r in baseline}
    require(
        len(prior) == len(baseline) == len(rows)
        and set(prior) == {r["recording_sha256"] for r in rows},
        "baseline is incomplete or contains duplicate recordings",
    )
    for row in rows:
        before = prior[row["recording_sha256"]]
        require(
            all(
                before[k] == row[k]
                for k in ("provider", "endpoint", "model", "observed", "wire_sha256")
            )
            and type(before["error"]) is type(before["local"]) is int
            and before["error"] == before["local"] - row["observed"],
            "baseline uses different models or has inconsistent measurements",
        )
    return {key: r["error"] for key, r in prior.items()}


def replay(checkout, cache, manifest, baseline=None):
    from holdout import direct_input, embedding_checkpoints, router_input
    from tocolo import CounterPool

    checkpoints = embedding_checkpoints(cache)
    rows = []
    with CounterPool(str(cache)) as pool:
        for pin, item in recordings(checkout, manifest):
            if pin["file"].startswith("openrouter/"):
                row = router_input(pin, item, pool, checkpoints)
                row["provider"] = "openrouter"
            else:
                row = direct_input(pin, item, pool)
            rows.append(row)
    previous = None
    if baseline is not None:
        require(
            baseline["files_sha256"] == manifest["files_sha256"],
            "baseline uses a different recording set",
        )
        previous = compare(rows, baseline["rows"])
    return {
        "revision": manifest["revision"],
        "files_sha256": manifest["files_sha256"],
        "bodies": len({row["wire_sha256"] for row in rows}),
        "summary": summarize(rows, previous),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="local ReqLLM source directory")
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "target/verification/assets"
    )
    parser.add_argument("--out", type=Path, help="new file for per-record diagnostics")
    parser.add_argument(
        "--baseline", type=Path, help="an earlier --out for the same selection"
    )
    args = parser.parse_args()
    result = replay(
        args.checkout,
        args.cache,
        read(MANIFEST),
        read(args.baseline) if args.baseline else None,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
