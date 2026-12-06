"""Compare fixed Grok Chat Completions inputs and inspect the multi-agent probe controls."""

import argparse
import ast
import hashlib
import json
from collections import Counter as Frequencies
from pathlib import Path

from score_hosted_probes import diagnostic_texts, load_source, measured_counts, score
from score_public_usage import ROOT, Counter
from score_sdk_recordings import git

REVISION = "5c055a6139e9b1845ea5e883f4c97c1335838d2b"
MODELS = ("grok-4.20-0309-non-reasoning", "grok-4.20-0309-reasoning", "grok-4.3")
MULTI = "grok-4.20-multi-agent-0309"
DIRECT = {
    "route": "x-ai/grok-4.20",
    "date": "2026-09-03",
    "sha256": "b8f7715082afcee43d19d8bebd6c930ba2fb757c4266afb56c18315c46753d19",
}


def archive_comparison(repo, cache):
    source = git(repo, "show", REVISION + ":src/hermes_grok_bench/tasks.py")
    tasks = {}
    for node in ast.parse(source).body:
        if (
            not isinstance(node, ast.Assign)
            or not isinstance(node.value, ast.Call)
            or getattr(node.value.func, "id", None) != "Task"
        ):
            continue
        fields = {k.arg: k.value for k in node.value.keywords}
        if "tools" in fields:
            continue
        messages = ast.literal_eval(fields["messages"])
        if [m["role"] for m in messages] != ["system", "user"]:
            raise ValueError("Comparison requires the same two message roles")
        tasks[ast.literal_eval(fields["id"])] = [m["content"] for m in messages]
    math_id, code_id = "math_multiplication", "code_is_prime"
    if set(tasks) != {math_id, code_id}:
        raise ValueError("Unexpected fixed tasks")
    runs = {m: [] for m in MODELS}
    files = (
        git(repo, "ls-tree", "--name-only", REVISION + ":results").decode().splitlines()
    )
    for file in sorted(f for f in files if f.endswith(".json") and f != "latest.json"):
        run = json.loads(git(repo, "show", REVISION + ":results/" + file))
        if MULTI not in run["models_skipped"] or file != run["run_id"] + ".json":
            raise ValueError("Unexpected benchmark batch")
        for model in MODELS:
            records = [
                r
                for r in run["records"]
                if r["model"] == model and r["task_id"] in tasks
            ]
            if not records and model not in run["models_tested"]:
                continue
            if (
                len(records) != 2
                or {r["task_id"] for r in records} != tasks.keys()
                or any(
                    r["status"] != 200
                    or r["input_tokens"] <= 0
                    or r["tool_calls_count"] != 0
                    for r in records
                )
            ):
                raise ValueError(
                    f"Incomplete tool-free comparison in {file} for {model}"
                )
            counts = {r["task_id"]: r["input_tokens"] for r in records}
            runs[model].append(
                {
                    "run": run["run_id"],
                    **counts,
                    "difference": counts[code_id] - counts[math_id],
                }
            )
    report = {}
    for model in ("gpt-4o", *MODELS):
        with Counter(model, cache=cache) as c:
            local = {
                k: sum(c.text(text)["tokens"] for text in messages)
                for k, messages in tasks.items()
            }
            if "missing_asset" in c.text("")["method"]:
                raise ValueError(f"Missing asset for {model}")
        report[model] = {
            "visible_text": local,
            "local_difference": local[code_id] - local[math_id],
        }
        if model in runs:
            report[model]["archived_requests_by_run"] = runs[model]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "cache", "sources", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    fixture = json.loads(
        (ROOT / "tests/fixtures/hosted_probe_sources.json").read_bytes()
    )
    samples = diagnostic_texts(args.sources, fixture, args.fetch)
    with Counter("gpt-4o") as c:
        baseline = [c.text(t)["tokens"] for t in samples.values()]
    observed = measured_counts(
        "OpenRouter Grok 4.20", DIRECT, args.sources, samples, baseline, args.fetch
    )
    other = measured_counts(
        "grok-4.3",
        fixture["routes"]["grok-4.3"],
        args.sources,
        samples,
        baseline,
        args.fetch,
    )
    with Counter("grok-4.3", cache=args.cache) as c:
        scores = score(
            samples, [c.text(t)["tokens"] for t in samples.values()], observed
        )
    slug = "x-ai/grok-4.20-multi-agent"
    url = "https://yfarmx.com/api/model-compare?a=x-ai%2Fgrok-4.20-multi-agent&b=openai%2Fgpt-4o"
    evidence = json.loads(
        load_source(args.sources / "x-ai--grok-4.20-multi-agent.json", url, args.fetch)
    )
    target = evidence["models"][slug]
    rows = [
        (k, target["counts"].get(k), k in target["corrupt"]) for k in sorted(samples)
    ]
    if (
        hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        != "28cb7380b584d7b8bf40a5ef649fc14cedef95c8b13e79f4473b5f6479d66dfc"
        or target["measured"]
        or target["measured_at"] != "2026-10-17"
        or target["counts"].keys() != target["corrupt"].keys()
        or evidence["models"]["openai/gpt-4o"]["counts"]
        != dict(zip(samples, baseline, strict=True))
    ):
        raise ValueError("Unrecognized multi-agent evidence")
    report = {
        "repository": "https://github.com/Julientalbot/hermes-grok-bench",
        "revision": REVISION,
        "tool_free_inputs": archive_comparison(args.repo, args.cache),
        "diagnostic_source": "YFarmX AI Fingerprinting",
        "single_agent_gateway": {
            **DIRECT,
            "generic": score(samples, baseline, observed),
            "grok_word_profile": scores,
            "comparable_to_grok_4.3": len(observed.keys() & other.keys()),
            "equal_to_grok_4.3": sum(v == other.get(k) for k, v in observed.items()),
        },
        "multi_agent_gateway": {
            "url": url,
            "date": target["measured_at"],
            "reported": len(target["counts"]),
            "rejected_by_source": dict(Frequencies(target["corrupt"].values())),
            "usable": 0,
        },
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
