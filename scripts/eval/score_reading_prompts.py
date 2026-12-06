"""Replay published input usage on the same bilingual reading prompts across providers."""

import argparse
import ast
import hashlib
import json
import subprocess
from collections import defaultdict
from functools import cache
from pathlib import Path

from score_public_usage import Counter
from score_responses import blob

REV = "cbeeb7664c701fd4b93938d2ba5fc59fbf5c5bc2"
FORMATTERS = {
    "qa-eval/answer.py": "a2eb67dda6b85911666727dd2a67a1ce37e6afd8",
    "qa-eval/answer_ceiling.py": "f7e5929f252ea8c710d4e8aa1a87408d3a38fa0e",
}
LANGUAGES = {"en": "English", "ja": "Japanese"}
ROUTES = {
    **{
        "openai_" + m: m
        for m in (
            "gpt-6-astra",
            "gpt-6-sol",
            "gpt-6-luna",
            "gpt-6.1-sol",
            "gpt-6.1-terra",
        )
    },
    **{
        "google_gemini-4-" + m: "gemini-4-" + m
        for m in ("argon", "carbon", "hydrogen", "neon")
    },
    "openrouter_minimax_minimax-m4": "MiniMax-M4",
    "openrouter_minimax_minimax-m3.1-flash_free": "MiniMax-M3.1-Flash",
    "openrouter_amazon_ergo-1.0": "amazon.ergo-1.0",
    "openrouter_baidu_ernie-5.5-flash-preview_free": "baidu/ERNIE-5.5-Flash-Preview",
    "openrouter_nvidia_nemotron-3.5-super-vl_free": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "openrouter_tencent_hy4": "tencent/Hy4",
    "openrouter_tencent_hy4-flash": "tencent/Hy4-flash",
    "openrouter_thinkingmachines_inkling-2-small": "thinkingmachines/Inkling-2-Small",
    "openrouter_deepseek_deepseek-v4.1-flash-1017": "deepseek-flash",
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def rows(repo, rev, path):
    return [
        json.loads(line) for line in blob(repo, rev, path).splitlines() if line.strip()
    ]


@cache
def inputs(repo, rev, lang):
    for name, digest in FORMATTERS.items():
        if git(repo, "rev-parse", f"{rev}:{name}") != digest:
            raise ValueError(f"Prompt builder changed at {rev}: {name}")
    module = ast.parse(blob(repo, rev, "qa-eval/answer_ceiling.py"))
    preamble = next(
        ast.literal_eval(n.value)
        for n in module.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "CEILING_PREAMBLE" for t in n.targets
        )
    )
    chapters = defaultdict(list)
    for scene in rows(repo, rev, f"all/{lang}-gemini.jsonl"):
        chapter, segment = scene["chapter"], scene["segment"]
        if chapter and segment:
            chapters[chapter].append((segment, scene["response"]["translation"]))
    prompts, expanded = [], []
    for question in rows(repo, rev, f"questions-{lang}.jsonl"):
        gold = sorted(question["chapters"])
        context = "\n\n".join(
            f"[Chapter {n}]\n" + "\n\n".join(t for _, t in sorted(chapters[n]))
            for n in gold
        )
        prompts.append(
            preamble.format(lang_name=LANGUAGES[lang])
            + "\n\nQuestion: "
            + question["question"]
            + "\n\nContext:\n"
            + context
        )
        expanded.append([str(n) for n in gold])
    if len(prompts) != 50 or len(set(prompts)) != 50:
        raise ValueError("Incomplete question set")
    return prompts, expanded


def scores(predictions, totals):
    differences = [abs(x - y) for x, y in zip(predictions, totals, strict=True)]
    return {
        "matches": differences.count(0),
        "n": len(totals),
        "max_absolute_error": max(differences),
        "mean_absolute_error": sum(differences) / len(totals),
        "relative_absolute_error": sum(differences) / sum(totals),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "cache", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo
    if git(repo, "rev-parse", "--is-shallow-repository") != "false":
        raise ValueError(
            "A full history is needed to verify the input at each recording"
        )
    report = {"revision": REV, "languages": {}}
    for lang in LANGUAGES:
        prompts, expanded = inputs(repo, REV, lang)
        result = {
            "prompt_sha256": [hashlib.sha256(p.encode()).hexdigest() for p in prompts],
            "routes": {},
        }
        report["languages"][lang] = result
        with Counter("sonar-reasoning-pro") as generic:
            baseline = [generic.text(p)["tokens"] for p in prompts]
        for route, model in ROUTES.items():
            path = f"qa-eval/results/ceiling-{route}-{lang}.jsonl"
            commits = git(repo, "log", "--format=%H", REV, "--", path).splitlines()
            if len(commits) != 1:
                raise ValueError(f"Expected one immutable recording commit for {path}")
            latest = commits[0]
            if inputs(repo, latest, lang) != (prompts, expanded):
                raise ValueError(f"Historical prompt drift in {path}")
            records = sorted(rows(repo, latest, path), key=lambda r: r["question_id"])
            if [r["question_id"] for r in records] != list(range(1, 51)) or [
                r["expanded"] for r in records
            ] != expanded:
                raise ValueError(f"Question mismatch in {path}")
            totals = [r["usage"]["input_tokens"] for r in records]
            if any(type(v) is not int or v <= 0 for v in totals):
                raise ValueError(f"Incomplete usage in {path}")
            with Counter(model, cache=args.cache) as c:
                method = c.text("")["method"]
                if "missing_asset" in method:
                    raise ValueError(f"Missing tokenizer for {model}")
                raw = [c.text(p)["tokens"] for p in prompts]
                entry = {
                    "model": model,
                    "method": method,
                    "recording_commit": latest,
                    "reported": totals,
                    "raw": raw,
                    "raw_vs_request": scores(raw, totals),
                    "generic_vs_request": scores(baseline, totals),
                }
                if route.startswith("openai_") or model in {
                    "MiniMax-M4",
                    "amazon.ergo-1.0",
                    "gemini-4-argon",
                    "gemini-4-carbon",
                    "gemini-4-hydrogen",
                }:
                    predicted = [c.user_message(p)["tokens"] for p in prompts]
                    entry["user_message_vs_request"] = scores(predicted, totals)
                result["routes"][route] = entry
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
