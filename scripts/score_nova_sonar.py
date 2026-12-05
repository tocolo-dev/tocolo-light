"""Replay public Bedrock multilingual receipts and one archived Sonar research response."""

import argparse
import ast
import hashlib
import io
import json
import re
import tokenize
from pathlib import Path

from compare_proxies import Counter
from score_hosted_probes import load_source
from score_sdk_recordings import git

BEDROCK = "3cfdf8d8b2b0faa09c72f516381f2a57cfbaecac"
DATES = ("2026-09-25", "2026-10-01")
MODELS = {
    "Nova 2 Lite": "amazon.nova-2-lite-v1:0",
    "Nova Lite": "amazon.nova-lite-v1:0",
    "Claude Haiku 4.5": "claude-haiku-4-5-20251001",
    "Claude Sonnet 5": "claude-sonnet-5",
}
ISSUE = "https://api.github.com/repos/raymondclowe/autodidact-agent/issues/10"
ISSUE_DIGEST = "1de4c55eae999405f33fa136f83f4985869dd672312382f00e6670aa145e2694"


def bedrock(args):
    files = [f"measurements/01-tokens-{date}.json" for date in DATES]
    first, repeat = [
        json.loads(git(args.repo, "show", f"{BEDROCK}:{name}")) for name in files
    ]
    if first["texts"] != repeat["texts"] or first["models"] != repeat["models"]:
        raise ValueError("Expected a repeat on the same requests")
    report = {}
    for label, model in MODELS.items():
        row = first["models"][label]
        identifier = row["model_id"].split(".", 1)[1].removeprefix("anthropic.")
        if identifier != model and identifier != model + "-v1:0":
            raise ValueError("Unexpected Bedrock model")
        result = {"reported_input": row["input_tokens"], "candidates": {}}
        candidates = [model]
        if label == "Nova 2 Lite":
            candidates.extend(["command-a-plus-05-2026", "amazon.nova-lite-v1:0"])
        for candidate in candidates:
            # Preserve the historical generic baseline under the original report key.
            deployed = "gpt-4o" if candidate == "amazon.nova-2-lite-v1:0" else candidate
            with Counter(deployed, cache=args.cache) as counter:
                if "missing_asset" in counter.text("")["method"]:
                    raise ValueError(f"Missing candidate {candidate}")
                counts = {
                    lang: counter.text(s)["tokens"]
                    for lang, s in first["texts"].items()
                }
            offset = row["input_tokens"]["hi"] - counts["hi"]
            errors = {
                lang: count + offset - row["input_tokens"][lang]
                for lang, count in counts.items()
                if lang != "hi"
            }
            result["candidates"][candidate] = {
                "raw_counts": counts,
                "greeting_offset": offset,
                "remaining_signed_errors": errors,
                "absolute_error_sum": sum(map(abs, errors.values())),
            }
        report[model] = result
    base = f"https://github.com/spoecker/aws-th-community-day-2026-bedrock-fundamentals/blob/{BEDROCK}/"
    return {"sources": [base + f for f in [*files, "01_tokens.py"]], "models": report}


def sonar(args):
    item = json.loads(
        load_source(args.sources / "sonar-issue-10.json", ISSUE, args.fetch)
    )
    body = item["body"]
    if hashlib.sha256(body.encode()).hexdigest() != ISSUE_DIGEST:
        raise ValueError("Public issue body has changed")
    # The issue truncates the trailing citations array. All preceding fields are complete.
    prefix = body.split("=== RESPONSE AS JSON ===", 1)[1].split(
        ',\n  "citations": [', 1
    )[0]
    data = json.loads(prefix + "}")
    if data["model"] != "perplexity/sonar-deep-research" or len(data["choices"]) != 1:
        raise ValueError("Unexpected Sonar response")
    message = data["choices"][0]["message"]
    fields = {}
    for key in ("content", "reasoning"):
        value = message[key]
        literal = next(
            tokenize.generate_tokens(io.StringIO(body.split(key + "=", 1)[1]).readline)
        )
        if literal.type != tokenize.STRING or ast.literal_eval(literal.string) != value:
            raise ValueError(f"SDK and JSON representations differ on {key}")
        fields[key] = value
    usage = data["usage"]
    if not re.search(
        rf"CompletionUsage\(completion_tokens={usage['completion_tokens']}, prompt_tokens={usage['prompt_tokens']},",
        body,
    ):
        raise ValueError("Inconsistent usage fields")
    candidates = {}
    for model in (
        "gpt-4o",
        "deepseek-ai/DeepSeek-R1",
        "meta-llama/Llama-3.3-70B-Instruct",
    ):
        with Counter(model, cache=args.cache) as counter:
            if "missing_asset" in counter.text("")["method"]:
                raise ValueError(f"Missing candidate {model}")
            counts = {k: counter.text(v)["tokens"] for k, v in fields.items()}
        candidates[model] = {
            **counts,
            "sum": sum(counts.values()),
            "sum_minus_reported": sum(counts.values()) - usage["completion_tokens"],
        }
    return {
        "source": item["html_url"],
        "body_sha256": ISSUE_DIGEST,
        "completion_tokens": usage["completion_tokens"],
        "candidates": candidates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "sources", "cache", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    result = {"bedrock": bedrock(args), "sonar_deep_research": sonar(args)}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
