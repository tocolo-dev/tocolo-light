"""Replay the public OpenRouter October benchmark against local text counters."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter as Frequencies
from collections import defaultdict
from pathlib import Path
from statistics import median_low

from score_public_usage import Counter

ARCHIVE_SHA = "a38ee17a2eb7090f9f4849a605cc8214691c889ca0ae40c121259603592178e8"
PUBLICATION = "https://openrouter.ai/blog/tutorials/how-to-benchmark-llms/"
MODELS = {
    "anthropic/claude-haiku-5.5": "claude-haiku-5-5",
    "anthropic/claude-sonnet-5.5": "claude-sonnet-5-5",
    "openai/gpt-6-luna": "gpt-6-luna",
    "openai/gpt-6.1-sol": "gpt-6.1-sol",
    "google/gemini-3.8-flash": "gemini-3.8-flash",
    "deepseek/deepseek-v4.1-flash": "deepseek-flash",
    "x-ai/grok-4.7": "grok-4.7",
    "xiaomi/mimo-v2.6-flash": "mimo-v2.6-flash",
    "mistralai/mistral-large-4-0": "mistral-large-4",
    "z-ai/glm-5.3": "glm-5.3",
}


def read_study(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Companion archive differs from the publisher's checksum")
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("study-config.json"))
        protocol = json.loads(archive.read("study/protocol-original.json"))
        task_bytes = archive.read("study/tasks.json")
        if hashlib.sha256(task_bytes).hexdigest() != protocol["tasks_sha256"]:
            raise ValueError("Task file differs from the historical protocol")
        tasks = {t["id"]: t for t in json.loads(task_bytes)}
        trials = json.loads(archive.read("results/trials.json"))
        snapshots = {
            r["id"]: r for r in json.loads(archive.read("study/models-snapshot.json"))
        }
    if (
        set(MODELS) != set(protocol["models"])
        or set(config["models"]) != set(MODELS)
        or protocol["repeats"] != 3
        or len(trials) != 1800
        or Frequencies(t["split"] for t in tasks.values())
        != {"baseline": 40, "hard": 20}
    ):
        raise ValueError("Unexpected study design")
    groups = defaultdict(lambda: defaultdict(dict))
    generations = set()
    for r in trials:
        model, task, repeat = r["model"], r["task"], r["repeat"]
        if (
            r["status"] != "model_response"
            or r["returned_model"] != model
            or model not in MODELS
            or repeat not in (0, 1, 2)
            or tasks[task]["split"] != r["split"]
            or tasks[task]["category"] != r["category"]
            or r["trial_id"] != f"{protocol['version']}/{model}/{task}/r{repeat}"
            or not r["generation_id"]
            or r["generation_id"] in generations
            or not r["provider"]
            or type(r["prompt_tokens"]) is not int
            or r["prompt_tokens"] <= 0
            or repeat in groups[model][task]
        ):
            raise ValueError(f"Invalid selected response for {model}/{task}/{repeat}")
        generations.add(r["generation_id"])
        groups[model][task][repeat] = r
    # Unique (model, task, repeat) keys and 1,800 rows fill the 10 x 60 x 3 matrix.
    return tasks, groups, config["system"], snapshots


def predictions(model, cache, tasks, system):
    with Counter(model, cache=cache) as counter:
        method = counter.text("")["method"]
        if "missing_asset" in method:
            raise ValueError(f"Install the pinned tokenizer for {model}")
        system_count = counter.text(system)["tokens"]
        return method, {
            i: system_count + counter.text(t["prompt"])["tokens"]
            for i, t in tasks.items()
        }


def evaluate(tasks, observations, counts):
    # Give each calibration prompt equal weight even when providers disagree.
    offset = median_low(
        median_low(r["prompt_tokens"] for r in observations[i].values()) - counts[i]
        for i, t in tasks.items()
        if t["split"] == "baseline"
    )
    rows = {}
    errors = []
    exact_prompts = 0
    for i, task in tasks.items():
        if task["split"] != "hard":
            continue
        predicted = counts[i] + offset
        observed = [observations[i][r]["prompt_tokens"] for r in range(3)]
        misses = [abs(predicted - n) for n in observed]
        exact_prompts += not any(misses)
        errors.extend(misses)
        rows[i] = predicted
    return {
        "calibration_offset": offset,
        "all_repeats_exact_prompts": exact_prompts,
        "exact_responses": errors.count(0),
        "absolute_error_sum": sum(errors),
        "largest_error": max(errors),
        "predicted_holdout_totals": rows,
    }


def grok_invoice_check(tasks, system, cache, observations, native):
    # Test whether these prompts can distinguish a tokenizer boundary from
    # another feature of the fixed invoice template.
    comma_boolean = {}
    invoice_rows = {}
    with Counter("grok-4.7", cache=cache) as c:
        for i, task in tasks.items():
            text = task["prompt"]
            pieces = re.split(r"(?<=,)(?=(?:true|false)\b)", text)
            comma_boolean[i] = c.text(system)["tokens"] + sum(
                c.text(p)["tokens"] for p in pieces
            )
            invoice_rows[i] = native[i] + len(
                re.findall(r"^I[0-9]{3},", text, re.MULTILINE)
            )
    return {
        "identical_predictions_out_of_60": sum(
            comma_boolean[i] == invoice_rows[i] for i in tasks
        ),
        "comma_boolean_candidate": evaluate(tasks, observations, comma_boolean),
        "one_per_invoice_row_control": evaluate(tasks, observations, invoice_rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    tasks, groups, system, snapshots = read_study(args.archive)
    _, generic = predictions("gpt-4o", args.cache, tasks, system)
    report = {
        "publication": PUBLICATION,
        "archive_sha256": ARCHIVE_SHA,
        "calibration_tasks": 40,
        "holdout_tasks": 20,
        "repeats_per_task": 3,
        "routes": {},
    }
    for route, model in MODELS.items():
        observations = groups[route]
        method, native = predictions(model, args.cache, tasks, system)
        holdout = {i: observations[i] for i, t in tasks.items() if t["split"] == "hard"}
        report["routes"][route] = {
            "lexcount_id": model,
            "archived_snapshot": snapshots[route]["canonical_slug"],
            "method": method,
            "providers": dict(
                sorted(
                    Frequencies(
                        r["provider"]
                        for runs in observations.values()
                        for r in runs.values()
                    ).items()
                )
            ),
            "inconsistent_prompt_ids": sorted(
                i
                for i, runs in observations.items()
                if len({r["prompt_tokens"] for r in runs.values()}) > 1
            ),
            "holdout_observed": {
                i: [runs[r]["prompt_tokens"] for r in range(3)]
                for i, runs in holdout.items()
            },
            "generic": evaluate(tasks, observations, generic),
            "native": evaluate(tasks, observations, native),
        }
        if model == "grok-4.7":
            report["exploratory_grok_invoice_check"] = grok_invoice_check(
                tasks, system, args.cache, observations, native
            )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
