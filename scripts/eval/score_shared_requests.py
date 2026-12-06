"""Compare archived single-user OpenRouter requests on the same three sample files."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from score_nova import REVISION
from score_public_usage import ROOT, Counter

SAMPLES = ("prose", "code", "blended")
FILES = ("experiment-session5-raw.csv", "experiment-s5-expansion-raw.csv")
# Only use the recorded API ID to select a counter. Two contrary human-readable
# labels in the archive are reported separately below.
MAPPINGS = {
    "amazon/nova-pro-v1": "amazon.nova-pro-v1:0",
    "anthropic/claude-haiku-4.5": "claude-haiku-4-5",
    "anthropic/claude-sonnet-4.6": "claude-sonnet-4-6",
    "anthropic/claude-opus-4.6": "claude-opus-4-6",
    "anthropic/claude-opus-4.7": "claude-opus-4-7",
    "anthropic/claude-opus-4.8": "claude-opus-4-8",
    "cohere/command-a": "command-a-03-2025",
    "deepseek/deepseek-chat-v3": "deepseek-ai/DeepSeek-V3",
    "deepseek/deepseek-r1": "deepseek-ai/DeepSeek-R1",
    "meta-llama/llama-3.3-70b-instruct": "meta-llama/Llama-3.3-70B-Instruct",
    "nvidia/nemotron-3-ultra-550b-a55b:free": "nvidia/nemotron-3-ultra-550b-a55b",
}
DIRECT_PROVIDERS = {
    "anthropic",
    "cohere",
    "deepseek",
    "google",
    "mistralai",
    "moonshotai",
    "openai",
    "perplexity",
    "qwen",
    "x-ai",
    "z-ai",
}
POSSIBLE_LOCAL_FALLBACK = {"openai/o4-mini", "openai/gpt-5-nano"}
AMBIGUOUS = {"minimax/minimax-m2.5", "openai/gpt-5.3-codex"}


def archived(repo, path):
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{REVISION}:data/{path}"]
    )


def delta_errors(predicted, observed):
    prose_error = predicted["prose"] - observed["prose"]
    return {k: predicted[k] - observed[k] - prose_error for k in SAMPLES[1:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    models = {m["id"] for m in json.loads((ROOT / "data/models.json").read_bytes())}
    cohort = set(json.loads((ROOT / "tests/fixtures/proxy_cohort.json").read_bytes()))
    texts = {
        k: archived(args.repo, f"samples/{k}-sample.txt").decode() for k in SAMPLES
    }
    with Counter("gpt-4o") as baseline:
        generic = {k: baseline.text(t)["tokens"] for k, t in texts.items()}
    result = {
        "revision": REVISION,
        "samples_sha256": {
            k: hashlib.sha256(t.encode()).hexdigest() for k, t in texts.items()
        },
        "generic_raw": generic,
        "routes": {},
        "excluded": {},
    }
    for filename in FILES:
        groups = defaultdict(list)
        for row in csv.DictReader(
            io.StringIO(archived(args.repo, filename).decode("utf-8-sig"))
        ):
            groups[row["model_id"]].append(row)
        for route, rows in sorted(groups.items()):
            successful = [r for r in rows if r["status"] == "success"]
            provider, _, short = route.partition("/")
            direct = short if provider in DIRECT_PROVIDERS else route
            model = MAPPINGS.get(route, direct)
            if route in result["excluded"] or route in result["routes"]:
                raise ValueError(f"Duplicate study route {route}")
            if len(successful) != 3 or {r["sample_type"] for r in successful} != set(
                SAMPLES
            ):
                result["excluded"][route] = "incomplete public counts"
                continue
            if route in POSSIBLE_LOCAL_FALLBACK:
                result["excluded"][route] = (
                    "archived runner permits local tiktoken fallback"
                )
                continue
            if route in AMBIGUOUS or model not in models:
                result["excluded"][route] = (
                    "conflicting model ID and display name"
                    if route in AMBIGUOUS
                    else "no reviewed matching catalog ID"
                )
                continue
            observed = {r["sample_type"]: int(r["prompt_tokens"]) for r in successful}
            for row in successful:
                if (
                    int(row["word_count"]) != len(texts[row["sample_type"]].split())
                    or int(row["max_tokens"]) != 20
                    or float(row["temperature"]) != 0.0
                ):
                    raise ValueError(f"Sample mismatch for {route}")
            with Counter(model, cache=args.cache) as c:
                local = {k: c.text(t) for k, t in texts.items()}
                method = local["prose"]["method"]
                if "missing_asset" in method:
                    raise ValueError(f"Install the tokenizer for {model}")
            raw = {k: v["tokens"] for k, v in local.items()}

            result["routes"][route] = {
                "model": model,
                "original_cohort": model in cohort,
                "source_file": filename,
                "method": method,
                "observed_request": observed,
                "local_raw": raw,
                "local_delta_error": delta_errors(raw, observed),
                "generic_delta_error": delta_errors(generic, observed),
            }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
