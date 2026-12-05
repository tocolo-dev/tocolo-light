"""Replay published Gemini alias measurements with two prompt variants and a GPT-4o control."""

import argparse
import ast
import csv
import hashlib
import io
import json
from collections import Counter as Frequencies
from contextlib import ExitStack
from pathlib import Path

from score_public_usage import Counter, held_out, summary
from score_responses import blob

REV = "ecf29b7a33aefa52c3f29c9dd9c3d2120b84d57f"
MODELS = {
    "gemini_flash": "gemini-flash-latest",
    "gemini_flash_lite": "gemini-flash-lite-latest",
    "openai_4o": "gpt-4o-2024-11-20",
}
CANDIDATES = {
    "o200k_base": "gpt-4o",
    "gemma2": "gemini-embedding-2",
    "gemma3": "gemini-flash-latest",
    "gemma4": "gemini-3.5-flash",
}


def prompts(repo):
    # Read only the literal templates and their string concatenations from the pinned source.
    tree = ast.parse(blob(repo, REV, "capture/agent.py"))
    fields = {
        n.targets[0].id: n.value
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
    }

    def literal(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return literal(node.left) + literal(node.right)
        if isinstance(node, ast.Name) and node.id == "_SCHEMA_LINE":
            return literal(fields["_SCHEMA_LINE"])
        if ast.unparse(node) == "str(list(TYPOLOGY_TAGS))":
            return str(list(ast.literal_eval(fields["TYPOLOGY_TAGS"])))
        raise ValueError("Unexpected template expression")

    variants = fields["_VARIANTS"]
    systems = {
        literal(k): literal(v)
        for k, v in zip(variants.keys, variants.values, strict=True)
    }
    users = {}
    for line in blob(repo, REV, "data/battery/full.jsonl").splitlines():
        case = json.loads(line)
        serialized = case["serialized"]
        if hashlib.sha256(serialized.encode()).hexdigest() != case["content_sha256"]:
            raise ValueError("Mismatched case digest")
        users[case["case_id"]] = literal(fields["_USER_TEMPLATE"]).format(
            case=serialized
        )
    if len(set(users.values())) != 600 or len(users) != 600:
        raise ValueError("Expected 600 distinct cases")
    return systems, users


def receipts(repo, model, variant, system, users, replies):
    name = f"full_{model}_{variant}"
    data = blob(repo, REV, f"data/capture/runs_{name}.csv")
    freeze = json.loads(blob(repo, REV, f"data/frozen/{name}.freeze.json"))
    if hashlib.sha256(data).hexdigest() != freeze["sha256"]:
        raise ValueError("Frozen capture digest mismatch")
    observed, seen = {}, set()
    for r in csv.DictReader(io.StringIO(data.decode())):
        key = r["case_id"]
        expected = hashlib.sha256(
            (system + "\n\x1e\n" + users[key]).encode()
        ).hexdigest()[:16]
        if (
            r["mode"] != "REAL"
            or r["ok"] != "True"
            or r["api_model"] != MODELS[model]
            or r["prompt_hash"] != expected
        ):
            raise ValueError("Unverified receipt")
        seed = (key, r["seed_index"])
        n, out = int(r["input_tokens"]), int(r["output_tokens"])
        if seed in seen or n <= 0 or out <= 0 or observed.setdefault(key, n) != n:
            raise ValueError("Duplicate seed or conflicting input usage")
        seen.add(seed)
        if replies.setdefault(r["raw_response"], out) != out:
            raise ValueError("Conflicting output usage for the same reply")
    if seen != {(key, seed) for key in users for seed in ("0", "1")}:
        raise ValueError("Incomplete capture")
    return observed


def compare(raw, truth, training, holdout):
    offsets = Frequencies(truth[k] - raw[k] for k in training)
    frame = min(offsets, key=lambda n: (-offsets[n], n))
    errors = {k: raw[k] + frame - n for k, n in truth.items()}
    return {
        "fitted_request_offset": frame,
        "training": summary(errors, truth, training),
        "holdout": summary(errors, truth, holdout),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("repo", "cache", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    systems, users = prompts(args.repo)
    training = [k for k, text in users.items() if not held_out(text)]
    holdout = [k for k, text in users.items() if held_out(text)]
    report = {
        "revision": REV,
        "cases": len(users),
        "captures_per_request": 2,
        "models": {},
    }
    with ExitStack() as stack:
        counters = {
            name: stack.enter_context(Counter(id, cache=args.cache))
            for name, id in CANDIDATES.items()
        }
        methods = {k: v.text("")["method"] for k, v in counters.items()}
        if any("missing_asset" in v for v in methods.values()):
            raise ValueError("Missing candidate tokenizer")
        report["methods"] = methods
        user_counts = {
            k: {c: v.text(t)["tokens"] for c, t in users.items()}
            for k, v in counters.items()
        }
        for model, label in MODELS.items():
            replies = {}
            rows = {}
            for variant in ("v_terse", "v_fatf"):
                system = systems[variant]
                actual = receipts(args.repo, model, variant, system, users, replies)
                rows[variant] = {}
                for name, counter in counters.items():
                    framing_text = counter.text(system)["tokens"]
                    raw = {k: framing_text + n for k, n in user_counts[name].items()}
                    rows[variant][name] = compare(raw, actual, training, holdout)
            output = {}
            for name, c in counters.items():
                diffs = {s: c.text(s)["tokens"] - n for s, n in replies.items()}
                output[name] = summary(diffs, replies, replies)
            report["models"][label] = {"inputs": rows, "distinct_replies": output}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
