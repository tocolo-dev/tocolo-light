"""Compare identical requests in MiniMax's public first-party model verification runs."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter as Histogram
from collections import defaultdict
from pathlib import Path

from score_public_usage import Counter
from score_responses import blob

REV = "a257b11aa77739a3ff046c49299359f13ac9f02b"
MODELS = (
    "MiniMax-M2.5",
    "MiniMax-M2.7",
    "MiniMax-M3",
    "MiniMax-M3.1-Flash",
    "MiniMax-M4",
)


def request_key(request):
    # Preserve tool, message and nested object order. Only the routed model differs.
    payload = {k: v for k, v in request.items() if k != "model"}
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def load(repo, model):
    base = f"output-dir/{model}"
    files = subprocess.check_output(
        ["git", "-C", repo, "ls-tree", "-r", "--name-only", REV, base], text=True
    ).splitlines()
    files = sorted(p for p in files if p.endswith("_results.jsonl"))
    if [p.split("/")[2] for p in files] != [f"loop_{i:02}" for i in range(1, 11)]:
        raise ValueError(f"Missing verification loops for {model}")
    readings, texts = defaultdict(Histogram), {}
    for filename in files:
        indices = set()
        for line in blob(repo, REV, filename).splitlines():
            r = json.loads(line)
            req, resp = r["request"], r["response"]
            usage = resp["usage"]
            idx = r["data_index"]
            if (
                idx in indices
                or r["status"] != "success"
                or req["model"].lower() != model.lower()
                or resp["model"].lower() != model.lower()
                or type(usage["prompt_tokens"]) is not int
                or usage["prompt_tokens"] + usage["completion_tokens"]
                != usage["total_tokens"]
            ):
                raise ValueError(f"Inconsistent verification record in {filename}")
            indices.add(idx)
            key = request_key(req)
            readings[key][usage["prompt_tokens"]] += 1
            messages = req["messages"]
            if set(req) == {"model", "messages"} and len(messages) == 1:
                msg = messages[0]
                if (
                    set(msg) == {"role", "content"}
                    and msg["role"] == "user"
                    and isinstance(msg["content"], str)
                ):
                    texts[key] = msg["content"]
        if len(indices) != 102:
            raise ValueError(f"Incomplete loop in {filename}")
    return readings, texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "cache", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    report = {"revision": REV, "models": {}, "paired_with_m4": {}}
    consistent = {}
    for model in MODELS:
        observed, texts = load(args.repo, model)
        consistent[model] = {
            k: next(iter(v)) for k, v in observed.items() if len(v) == 1
        }
        with Counter(model, cache=args.cache) as c:
            if "missing_asset" in c.text("")["method"]:
                raise ValueError(f"Install tokenizer for {model}")
            plain = []
            for key, text in sorted(texts.items()):
                row = {
                    "request_sha256": key,
                    "raw": c.text(text)["tokens"],
                    "usage": dict(observed[key]),
                }
                if model == "MiniMax-M4":
                    row["user_message"] = c.user_message(text)["tokens"]
                plain.append(row)
        report["models"][model] = {
            "observations": sum(sum(v.values()) for v in observed.values()),
            "distinct_requests": len(observed),
            "conflicting_request_totals": len(observed) - len(consistent[model]),
            "single_user": plain,
        }
    current = consistent["MiniMax-M4"]
    for model in MODELS[:-1]:
        common = sorted(current.keys() & consistent[model].keys())
        differences = Histogram(current[k] - consistent[model][k] for k in common)
        report["paired_with_m4"][model] = {
            "identical_requests": len(common),
            "m4_minus_other_input_histogram": dict(sorted(differences.items())),
            "pairs_sha256": hashlib.sha256("\n".join(common).encode()).hexdigest(),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
