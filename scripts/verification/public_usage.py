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


def gemini_schema(config):
    if any(
        config.get(key) is not None
        for key in (
            "responseJsonSchema",
            "responseSchema",
            "response_json_schema",
            "response_schema",
        )
    ):
        return True
    formats = config.get("responseFormat") or config.get("response_format")
    for item in formats if isinstance(formats, list) else [formats]:
        if isinstance(item, dict) and isinstance(item.get("text"), dict):
            if any(item["text"].get(k) is not None for k in ("schema", "jsonSchema")):
                return True
    return False


def request_controls(body):
    """Classify verified wire fields without retaining the user's text or schemas."""
    labels = []
    tools = body.get("tools") or []
    if tools:
        if any(
            "functionDeclarations" in t or "function_declarations" in t for t in tools
        ):
            labels.append("function_declarations")
        else:
            labels.append("tools")
        if any(isinstance(t, dict) and t.get("input_examples") for t in tools):
            labels.append("input_examples")
    config = body.get("generationConfig") or body.get("generation_config") or {}
    formats = (
        body.get("output_format"),
        (body.get("output_config") or {}).get("format"),
        (body.get("text") or {}).get("format"),
        body.get("response_format"),
    )
    if gemini_schema(config) or any(
        isinstance(f, dict) and f.get("type") == "json_schema" for f in formats
    ):
        labels.append("schema")
    mode = (body.get("thinking") or {}).get("type")
    if mode in ("enabled", "adaptive", "disabled"):
        labels.append(f"thinking_{mode}")
    return "+".join(labels) or "other"


def summarize(rows, previous=None, *, by_controls=False):
    grouped = defaultdict(list)
    keys = set()
    for row in rows:
        key = row["provider"], row["endpoint"], row["model"], row["wire_sha256"]
        require(key not in keys, "duplicate request for the same model")
        keys.add(key)
        name = f"{row['provider']}/{row['endpoint']}"
        if by_controls:
            name += f"/{row['controls']}"
        grouped[name].append(row)

    summary = {}
    for name, group in sorted(grouped.items()):
        errors = [r["error"] for r in group]
        absolute = sorted(map(abs, errors))
        exact = [r for r in group if r.get("local_quality") == "exact"]
        stats = {
            "cases": len(group),
            "models": len({r["model"] for r in group}),
            "wire_bodies": len({r["wire_sha256"] for r in group}),
            "matches": errors.count(0),
            "exact_claims": len(exact),
            "exact_mismatches": sum(r["error"] != 0 for r in exact),
            "within_one": sum(x <= 1 for x in absolute),
            "under": sum(x < 0 for x in errors),
            "under_by_10_or_more": sum(x <= -10 for x in errors),
            "over_by_10_or_more": sum(x >= 10 for x in errors),
            "min_error": min(errors),
            "max_error": max(errors),
            "mean_absolute_error": sum(absolute) / len(errors),
            # Nearest-rank percentile. For fewer than 20 cases this is the maximum.
            "p95_absolute_error": absolute[(95 * len(errors) - 1) // 100],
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
            # Both paths already checked this value against the recorded bytes.
            row["controls"] = request_controls(item["request"]["canonical_json"])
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
        "by_controls": summarize(rows, previous, by_controls=True),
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
