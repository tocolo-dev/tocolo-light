"""Replay publicly recorded Gemini 4 prompt counts against local estimators."""

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import sentencepiece
from score_card_requests import score
from score_hosted_probes import diagnostic_texts, load_source
from score_public_usage import ROOT, Counter

REV = "b086cbe7e3c902ecc0a1f810cc3fe58346e98292"
BASE = (
    f"https://raw.githubusercontent.com/can1357/oh-my-pi/{REV}/crates/natives/fixtures"
)
FILES = {
    "language-tax": "c5b38d10ff969be2cc40e385c1b6823236382983d3e7763e98f29678a5b21546",
    "hydrogen": "c2d0a05c88373d63619bb11c7570387b6a88509d75ccedebc1932d1e00080719",
    "hydrogen-boundaries": "17eeb30a6b927d0a6324f3409bc110d0680093a3db821e0da07fd66d6e37c3ff",
    "openrouter": "7b072e4f8074ddbdc24386c72d6ab66818c19dd7a7f4308eac64e7745ba50a54",
}


def summary(rows, key):
    residuals = [abs(r[key] - r["reported_content"]) for r in rows]
    return {
        "cases": len(rows),
        "exact": residuals.count(0),
        "absolute_error_sum": sum(residuals),
        "max_error": max(residuals),
    }


def measurements(args, argon, hydrogen, gemma):
    suites = {}
    for key, sha in FILES.items():
        name = f"gemini4-{key}.json"
        data = load_source(args.sources / name, f"{BASE}/{name}", args.fetch)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Unexpected readings in {name}")
        source = json.loads(data)
        candidate = hydrogen if key.startswith("hydrogen") else argon
        if source["model"].removeprefix("google/") != "gemini-4-" + (
            "hydrogen" if candidate is hydrogen else "argon"
        ):
            raise ValueError(f"Unexpected route for {name}")
        rows = []
        for row in source["rows"]:
            if candidate is hydrogen and row.get("split") != "holdout":
                continue
            text = row["text"]
            observed = row["tokens"] if key == "language-tax" else row["prompt"] - 31
            rows.append(
                {
                    "case": row.get("language") or row["name"],
                    "reported_content": observed,
                    "gemma3_raw": gemma.text(text)["tokens"],
                    "reconstructed_raw": candidate.text(text)["tokens"],
                    "single_user_minus_31": candidate.user_message(text)["tokens"] - 31,
                }
            )
        suites[key] = {
            "source": f"{BASE}/{name}",
            "counts": rows,
            "scores": {
                k: summary(rows, k)
                for k in ("gemma3_raw", "reconstructed_raw", "single_user_minus_31")
            },
        }
    return suites


def shared_prompts(args, candidate):
    pin = json.loads((ROOT / "data/artifacts.json").read_bytes())[
        "can1357/oh-my-pi-gemini4"
    ]
    path = args.cache / pin["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError("Unexpected compressed vocabulary")
    proto = subprocess.check_output(["zstd", "-dc", str(path)])
    sp = sentencepiece.SentencePieceProcessor(model_proto=proto)

    def reference(text):
        total = 0
        for run in re.split(r"((?:\r\n)+|▁)", text):
            if run.startswith("\r\n"):
                total += (len(run) // 2 + 30) // 31
            elif run == "▁":
                total += 3
            else:
                # Find Unicode category transitions independently of the Rust iterator.
                cuts = (
                    [0]
                    + [
                        i
                        for i in range(1, len(run))
                        if unicodedata.category(run[i - 1]) == "Ll"
                        and unicodedata.category(run[i]) == "Lu"
                    ]
                    + [len(run)]
                )
                total += sum(len(sp.encode(run[a:b])) for a, b in pairwise(cuts))
        return total

    fixtures = ROOT / "tests/fixtures"
    suites = {
        k: {
            r["id"]: r["text"]
            for r in json.loads((fixtures / (k + ".json")).read_bytes())
        }
        for k in ("common_prompts", "tokenizer_edges")
    }
    manifest = json.loads((fixtures / "hosted_probe_sources.json").read_bytes())
    suites["diagnostics"] = diagnostic_texts(args.diagnostics, manifest, args.fetch)
    result = {}
    for suite, samples in suites.items():
        for name, text in samples.items():
            if candidate.text(text)["tokens"] != reference(text):
                raise ValueError(f"Raw vocabulary mismatch at {suite}/{name}")
        result[suite] = len(samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "sources", "diagnostics", "poker", "replay-work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    data = subprocess.check_output(
        [
            "node",
            str(ROOT / "scripts/replay_card_prompts.mjs"),
            args.poker,
            args.replay_work,
        ]
    )
    records = defaultdict(set)
    for line in data.splitlines():
        row = json.loads(line)
        if row["model"] == "google/gemini-4-neon":
            records[row["system"], row["user"]].add((row["hand"], row["input"]))
    distinct = {key: next(iter(v)) for key, v in records.items() if len(v) == 1}
    with (
        Counter("gemini-4-argon", cache=args.cache) as argon,
        Counter("gemini-4-hydrogen", cache=args.cache) as hydrogen,
        Counter("gemini-4-neon", cache=args.cache) as neon,
        Counter("gemini-2.5-pro", cache=args.cache) as gemma,
    ):
        if any(
            "missing_asset" in c.text("")["method"]
            for c in (argon, hydrogen, neon, gemma)
        ):
            raise ValueError(
                "Install Gemma 2, Gemma 3 and the reconstructed vocabulary"
            )
        report = {
            "vocabulary_revision": REV,
            "attribution": "oh-my-pi; Jonhisking / TokenSave, Language Tax Index v1.2 (CC BY 4.0)",
            "raw_matches_with_python_reference": shared_prompts(args, argon),
            "suites": measurements(args, argon, hydrogen, gemma),
            "neon_game_requests": {
                "source": "https://github.com/JohnnyTheTank/triple-action-poker-bench/tree/c70356f131fe0616efb299c9b3de457ffc503c11",
                "previous_gemma2": score(distinct, neon),
                "reconstructed": score(distinct, argon),
            },
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
