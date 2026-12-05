"""Compare local raw text counts with released OpenAI Responses and cross-provider receipts."""

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter as Histogram
from pathlib import Path

from score_public_usage import ROOT, Counter

EVENTS = "88c799958057a4af1fbc401929c1c07bd6a2b980"
PXPIPE = "7de7a6b89f1a957038dc20370bc495f0137978b0"
ASK = "Solve the math word problem. Show brief reasoning and end with exactly 'ANSWER: <number>'."
EXTRACT = "각 줄에서 방을 바꾼 두 사람을 줄 순서대로 적으세요. 한 줄에 한 쌍입니다."
ROUTES = {
    "gpt-6.1-sol": "",
    "gpt-6.1-terra": "_gpt-6.1-terra",
    "gpt-6.2-sol": "_gpt-6.2-sol",
    "gpt-6-luna": "_gpt-6-luna",
}
ARITHMETIC_ROUTES = {
    "gpt-6-astra": "responses",
    "gpt-6.1-sol": "responses",
    "gpt-6.2-sol": "responses",
    "gpt-6.2-astra": "responses",
    "gemini-4-carbon": "generateContent",
    "grok-4.7": "grok",
    "gemini-4-neon": "agent_cli",
    "gemini-4-hydrogen": "agent_cli",
}


def blob(repo, commit, path):
    return subprocess.check_output(["git", "-C", repo, "show", f"{commit}:{path}"])


def errors(rows, frame):
    if not rows or any(type(total) is not int or total <= 0 for _, total in rows):
        raise ValueError("Expected recorded positive integer input-token totals")
    diff = [abs(total - raw - frame) for raw, total in rows]
    return {
        "n": len(rows),
        "matches": diff.count(0),
        "largest_error": max(diff),
        "wape_request": sum(diff) / sum(total for raw, total in rows),
    }


def score_events(repo, model, suffix, c):
    prefix = "s5_room_swap"
    manifest = json.loads(blob(repo, EVENTS, f"{prefix}/manifest.json"))
    paths = (
        subprocess.check_output(
            [
                "git",
                "-C",
                repo,
                "ls-tree",
                "-r",
                "--name-only",
                EVENTS,
                f"{prefix}/results/openai{suffix}",
            ]
        )
        .decode()
        .splitlines()
    )
    documents = {doc["id"]: doc for doc in manifest}
    if len(documents) != len(manifest):
        raise ValueError("Duplicate document IDs in the archive manifest")
    seen = set()
    full, train, test = [], [], []
    held_documents = set()
    for path in paths:
        record = json.loads(blob(repo, EVENTS, path))
        name = record["id"]
        item = documents[name]
        if name in seen:
            raise ValueError(f"Duplicate full-document record for {name}")
        seen.add(name)
        if (
            record["model"] != model
            or record["seed"] != item["seed"]
            or record["length"] != item["length"]
        ):
            raise ValueError(f"Mismatched model or document in {path}")
        text = blob(repo, EVENTS, f"{prefix}/docs/{name}.txt").decode("utf8")
        full.append((c.text(text)["tokens"], record["usage"]["input_tokens"]))
        parts = json.loads(
            blob(repo, EVENTS, f"{prefix}/results/openai_extract{suffix}/{name}.json")
        )
        lines = [line for line in text.split("\n") if "방을 바꿨습니다." in line]
        chunks = [lines[i : i + 50] for i in range(0, len(lines), 50)]
        if (
            parts["model"] != model
            or parts["id"] != name
            or len(lines) != item["length"]
        ):
            raise ValueError(f"Unexpected extraction record for {name}")
        # Partition by document seed so every chunk from related documents stays together.
        target = train if item["seed"] < 2 else test
        if target is test:
            held_documents.add(name)
        for chunk, saved in zip(chunks, parts["chunks"], strict=True):
            if len(chunk) != saved["n_lines"]:
                raise ValueError("Chunk boundaries differ from measured request")
            prompt = "\n".join(chunk) + "\n\n" + EXTRACT
            target.append((c.text(prompt)["tokens"], saved["usage"]["input_tokens"]))
    offsets = Histogram(total - raw for raw, total in train)
    frame = min(offsets, key=lambda n: (-offsets[n], n))
    return {
        "plain_request_frame": 6,
        "plain": errors(full, 6),
        "structured_request_frame_fitted": frame,
        "structured_train": errors(train, frame),
        "held_out_documents": len(held_documents),
        "structured_holdout": errors(test, frame),
    }


def score_arithmetic(repo, cache):
    prefix = "eval/model-quality/results"
    questions = {
        r["i"]: r["question"]
        for r in json.loads(
            blob(repo, PXPIPE, "eval/sol-profile/novel-arithmetic-results.json")
        )["rows"]
    }
    report = {}
    for model, transport in ARITHMETIC_ROUTES.items():
        manifest = json.loads(
            blob(repo, PXPIPE, f"{prefix}/{model}/receipt-manifest.json")
        )
        rows, seen = [], set()
        with Counter(model, cache=cache) as c:
            for rec in manifest["receipts"]:
                m = re.fullmatch(r"arithmetic-text-(\d+)", rec["id"])
                if not m:
                    continue
                question = questions[int(m[1])]
                text = ASK + "\n\n" + question
                content = json.dumps(
                    [{"type": "input_text", "text": text}],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                if (
                    hashlib.sha256(content.encode()).hexdigest() != rec["requestHash"]
                    or hashlib.sha256(question.encode()).hexdigest()
                    != rec["sourceHash"]
                    or manifest["model"] != model
                    or text in seen
                ):
                    raise ValueError(f"Invalid receipt {model} {rec['id']}")
                seen.add(text)
                rows.append((c.text(text)["tokens"], rec["usage"]["inputTokens"]))
        if len(rows) != len(questions):
            raise ValueError(f"Incomplete coverage for {model}")
        gaps = [total - raw for raw, total in rows]
        report[model] = {
            "n": len(rows),
            "transport": transport,
            "distinct_raw_counts": len({raw for raw, _ in rows}),
            "distinct_recorded_totals": len({total for _, total in rows}),
            "request_minus_raw_range": [min(gaps), max(gaps)],
            "with_preexisting_six_token_frame": errors(rows, 6)
            if transport == "responses"
            else None,
        }
    return {
        "question_templates_after_replacing_numbers": len(
            {re.sub(r"\d+", "#", q) for q in questions.values()}
        ),
        "models": report,
    }


def score_google(cache):
    cases = json.loads((ROOT / "tests/fixtures/google_requests.json").read_bytes())
    results = {}
    for model in sorted({m for case in cases for m in case["recordings"]}):
        with Counter(model, cache=cache) as c:
            rows = {}
            for case in cases:
                recorded = case["recordings"].get(model)
                if recorded is None:
                    continue
                local = c.text(case["text"])
                if "missing_asset" in local["method"]:
                    raise ValueError(f"Missing tokenizer for {model}")
                total = recorded["request_tokens"]
                rows[case["id"]] = {
                    "raw": local["tokens"],
                    "request": total,
                    "request_minus_raw": total - local["tokens"],
                    "runs": recorded["n"],
                }
            results[model] = rows
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--pxpipe", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "events_revision": EVENTS,
        "pxpipe_revision": PXPIPE,
        "korean_documents": {},
        "shared_arithmetic": score_arithmetic(args.pxpipe, args.cache),
        "google_requests": score_google(args.cache),
    }
    for model, suffix in ROUTES.items():
        with Counter(model, cache=args.cache) as c:
            report["korean_documents"][model] = score_events(
                args.events, model, suffix, c
            )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
