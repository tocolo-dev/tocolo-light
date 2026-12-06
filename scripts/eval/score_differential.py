"""Score local text deltas on the same short inputs as pinned public gateway records."""

import argparse
import json
from pathlib import Path

from score_public_usage import Counter
from score_responses import blob

REVISION = "f0fad719bf9707ccc3706683bfd4143d108011c0"
# The free and regular provider routes can be served differently. Only
# identifiers with an unambiguous matching record are included here.
ROUTES = {
    "claude-haiku-5-5": "claude-haiku-5-5",
    "deepseek-v4-pro": "deepseek-v4-pro",
    "gemini-4-argon": "gemini-4-argon",
    "glm-5.3": "glm-5.3",
    "gpt-5.6-luna": "gpt-5.6-luna",
    "gpt-6-luna": "gpt-6-luna",
    "grok-4.7": "grok-4.7",
    "kimi-k3.1-pro": "kimi-k3.1-pro",
    "MiniMax-M3.1-Flash": "minimax-m3.1-flash",
    "qwen3.7-plus": "qwen3.7-plus",
    "qwen3.8-flash": "qwen3.8-flash",
    "qwen3.8-max": "qwen3.8-max",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    corpus = json.loads(blob(args.archive, REVISION, "stealthprint/data/probes.json"))
    probes = dict(corpus["probes"])
    report = {"revision": REVISION, "total_probes": len(probes), "models": {}}
    for model, name in ROUTES.items():
        saved = json.loads(blob(args.archive, REVISION, f"fingerprints/{name}.json"))
        if saved["model"] != name or saved["count_integrity"]["status"] != "trusted":
            raise ValueError(f"Invalid profile for {model}")
        with Counter(model, cache=args.cache) as counter:
            base = counter.text(corpus["base"])
            if "missing_asset" in base["method"]:
                raise ValueError(f"Missing tokenizer for {model}")
            trimmed_base = counter.text(corpus["base"].rstrip())["tokens"]
            rows = {}
            for key, target in saved["l1_delta"].items():
                if type(target) is not int:
                    raise ValueError(f"Invalid recorded delta for {model}/{key}")
                formatted = corpus["base"] + probes[key]
                count = counter.text(formatted)["tokens"]
                trimmed_delta = (
                    counter.text(formatted.rstrip())["tokens"] - trimmed_base
                )
                rows[key] = {
                    "local_delta": count - base["tokens"],
                    "rstrip_delta": trimmed_delta,
                    "recorded_delta": target,
                }
        errors = [abs(v["local_delta"] - v["recorded_delta"]) for v in rows.values()]
        report["models"][model] = {
            "method": base["method"],
            "matches": errors.count(0),
            "available": len(rows),
            "matches_if_rstripped": sum(
                v["rstrip_delta"] == v["recorded_delta"] for v in rows.values()
            ),
            "largest_error": max(errors),
            "probes": rows,
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
