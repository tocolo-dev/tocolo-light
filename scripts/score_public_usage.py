"""Validate inferred raw-text counts against public, fixed-context request records."""

import argparse
import hashlib
import json
import sys
from collections import Counter as Frequencies
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings/python"))
from lexcount import Counter

# The SHA pins both the records and the dataset card describing the request.
SOURCES = {
    "glm-5.4": (
        "glm-5.4-reasoning-145x",
        "92d72b08352378b68f436a27f1f61a38dbc1850b",
        "corpus.jsonl",
        "z-ai/glm-5.4",
    ),
    "qwen4-max": (
        "qwen4-max-reasoning-250x",
        "5cd665c093f54824bf202f2240e0f6613c468c94",
        "corpus.jsonl",
        "qwen/qwen4-max",
    ),
    "kimi-k3.1-pro": (
        "coder-kimi-k3.1-pro-lfm3",
        "bb642919eb59f90473d970c87058be623bfdef6f",
        "raw/corpus.jsonl",
        "moonshotai/kimi-k3.1-pro",
    ),
}


CHECKSUMS = {
    "glm-5.4": "0616b94a0cf082a0d00c5f872fde9f843007dd3b56163b718ecf8d5861e5fdfc",
    "qwen4-max": "d33e3f8a8963a162ba31b936790a8e08b86ecdcf84e8164aff2bf515decc006f",
    "kimi-k3.1-pro": "9362b19770a17aa9d31665877ee4ed4903827fea5b1d07781efab494eea17e05",
}


def load_requests(model, directory, fetch):
    repo, revision, name, served = SOURCES[model]
    path = directory / revision / name
    if fetch and not path.exists():
        url = f"https://huggingface.co/datasets/AJ-Gonzalez/{repo}/resolve/{revision}/{name}"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[model]:
        raise ValueError(f"Invalid source checksum for {model}")
    rows = {}
    systems = set()
    for line in data.splitlines():
        row = json.loads(line)
        if row["served_model"] != served or [m["role"] for m in row["messages"]] != [
            "system",
            "user",
            "assistant",
        ]:
            raise ValueError(f"Unexpected recorded request for {model}")
        system, user = [m["content"] for m in row["messages"][:2]]
        systems.add(system)
        usage = row["usage"]
        if any(
            usage.get("prompt_tokens_details", {}).get(k, 0)
            for k in ("audio_tokens", "video_tokens")
        ):
            raise ValueError("Expected text-only input")
        n = usage["prompt_tokens"]
        if type(n) is not int or n < 1 or rows.setdefault(user, n) != n:
            raise ValueError("Conflicting or invalid request count")
    if len(systems) != 1:
        raise ValueError("A fixed system message is required for this comparison")
    return rows


def held_out(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 3 == 0


def summary(residuals, actual, subset):
    absolute = [abs(residuals[t]) for t in subset]
    return {
        "n": len(subset),
        "matches": absolute.count(0),
        "max_abs": max(absolute),
        "wape": sum(absolute) / sum(actual[t] for t in subset),
    }


def score(counter, actual, shared):
    prediction = {t: counter.text(t)["tokens"] for t in actual}
    training = [t for t in actual if not held_out(t)]
    test = [t for t in actual if held_out(t)]
    offsets = Frequencies(actual[t] - prediction[t] for t in training)
    # Deterministic tie break in case a future corpus has multiple modes.
    offset = min(offsets, key=lambda n: (-offsets[n], n))
    residuals = {t: prediction[t] + offset - n for t, n in actual.items()}
    return {
        "fitted_fixed_context": offset,
        "training": summary(residuals, actual, training),
        "holdout": summary(residuals, actual, test),
        "shared_holdout": summary(residuals, actual, [t for t in test if t in shared]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download the three public recorded datasets",
    )
    args = p.parse_args()
    records = {m: load_requests(m, args.sources, args.fetch) for m in SOURCES}
    shared = set.intersection(*(set(rows) for rows in records.values()))
    result = {"shared_distinct_user_prompts": len(shared), "models": {}}
    with Counter("gpt-4o") as baseline:
        for model, rows in records.items():
            with Counter(model, cache=args.cache) as c:
                method = c.text("")["method"]
                if "proxy" in method:
                    raise ValueError(f"Provision the tokenizer for {model}")
                result["models"][model] = {
                    "method": method,
                    "unique_inputs": len(rows),
                    "native": score(c, rows, shared),
                    "baseline": score(baseline, rows, shared),
                }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
