"""Score public OpenRouter usage against text reconstructed by replay_card_prompts.mjs."""

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median_low

from score_public_usage import ROOT, Counter
from score_responses import errors

MODELS = {
    "openai/gpt-6.2-astra": "gpt-6.2-astra",
    "google/gemini-4-neon": "gemini-4-neon",
    "minimax/minimax-m4": "MiniMax-M4",
    "anthropic/claude-opus-5.5": "claude-opus-5-5",
    "anthropic/claude-fable-5.2": "claude-fable-5-2",
    "moonshotai/kimi-k3.1-pro": "kimi-k3.1-pro",
    "z-ai/glm-5.4": "glm-5.4",
    "qwen/qwen3.8-2.4t-a95b": "qwen3.8-max",
    "deepseek/deepseek-v4-pro-0813": "deepseek-v4-pro",
}


def score(records, c):
    train, test = [], []
    systems = {key[0] for key in records}
    if len(systems) != 1:
        raise ValueError("This scoring protocol requires a fixed system message")
    system_count = c.text(next(iter(systems)))["tokens"]
    for (_, user), (hand, total) in records.items():
        target = test if hand % 3 == 0 else train
        target.append((system_count + c.text(user)["tokens"], total))
    frame = median_low([total - raw for raw, total in train])
    return {
        "training_request_overhead": frame,
        "train": errors(train, frame),
        "holdout": errors(test, frame),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--poker", type=Path, required=True)
    p.add_argument(
        "--replay-work",
        type=Path,
        required=True,
        help="Node 22.17+ workspace containing zod 3.25.76",
    )
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = subprocess.check_output(
        [
            "node",
            str(ROOT / "scripts/replay_card_prompts.mjs"),
            args.poker,
            args.replay_work,
        ]
    )
    by_model = defaultdict(lambda: defaultdict(set))
    for line in data.splitlines():
        r = json.loads(line)
        by_model[MODELS[r["model"]]][r["system"], r["user"]].add(
            (r["hand"], r["input"])
        )
    results = {
        "archive_revision": "c70356f131fe0616efb299c9b3de457ffc503c11",
        "qualifying_requests_before_deduplication": len(data.splitlines()),
        "models": {},
    }
    with Counter("gpt-4o") as baseline:
        for model, groups in sorted(by_model.items()):
            clean = {k: next(iter(v)) for k, v in groups.items() if len(v) == 1}
            with Counter(model, cache=args.cache) as c:
                method = c.text("")["method"]
                if "missing_asset" in method:
                    raise ValueError(f"Missing tokenizer for {model}")
                results["models"][model] = {
                    "method": method,
                    "distinct_inputs": len(clean),
                    "conflicting_inputs_excluded": len(groups) - len(clean),
                    "current": score(clean, c),
                    "baseline": score(clean, baseline),
                }
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
