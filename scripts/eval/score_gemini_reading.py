"""Compare Gemini vocabulary and calibration errors on chapter-disjoint reading prompts."""

import argparse
import hashlib
import json
from pathlib import Path

from score_gemini4_vocabulary import BASE, FILES
from score_hosted_probes import load_source
from score_public_usage import ROOT, Counter
from score_reading_prompts import LANGUAGES, REV, inputs, scores

CANDIDATES = (
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-2.5-pro",
    "google/gemma-4-31B-it",
    "gpt-4o",
)
ROUTES = ("argon", "carbon", "hydrogen", "neon")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "cache", "sources", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    archive = json.loads((ROOT / "docs/evidence/reading-prompt-results.json").read_bytes())
    if archive["revision"] != REV:
        raise ValueError("Unexpected receipt revision")
    report = {"revision": REV, "languages": {}}
    name = "gemini4-hydrogen.json"
    data = load_source(args.sources / name, f"{BASE}/{name}", args.fetch)
    if hashlib.sha256(data).hexdigest() != FILES["hydrogen"]:
        raise ValueError("Unexpected Hydrogen fixture")
    upstream = [r for r in json.loads(data)["rows"] if r.get("split") == "holdout"]
    for lang in LANGUAGES:
        data = archive["languages"][lang]
        prompts, chapters = inputs(args.repo, REV, lang)
        if [hashlib.sha256(p.encode()).hexdigest() for p in prompts] != data[
            "prompt_sha256"
        ]:
            raise ValueError("Unexpected prompt bytes")
        # Split halfway through the range of chapter numbers present in the prompts. Drop mixed prompts to avoid reusing a chapter.
        boundary = max(int(ch) for group in chapters for ch in group) // 2
        train = [
            i for i, g in enumerate(chapters) if all(int(ch) <= boundary for ch in g)
        ]
        test = [
            i for i, g in enumerate(chapters) if all(int(ch) > boundary for ch in g)
        ]
        totals = {r: data["routes"]["google_gemini-4-" + r]["reported"] for r in ROUTES}
        cases = list(zip(*totals.values(), strict=True))
        result = {
            "last_training_chapter": boundary,
            "train_questions": [i + 1 for i in train],
            "holdout_questions": [i + 1 for i in test],
            "all_four_agree": sum(len(set(v)) == 1 for v in cases),
            "different_totals": {
                i + 1: dict(zip(ROUTES, v, strict=True))
                for i, v in enumerate(cases)
                if len(set(v)) > 1
            },
            "candidates": {},
        }
        raw_counts = {}
        for model in CANDIDATES:
            with Counter(model, cache=args.cache) as c:
                method = c.text("")["method"]
                if "missing_asset" in method:
                    raise ValueError(f"Install tokenizer for {model}")
                counts = [c.text(p)["tokens"] for p in prompts]
                raw_counts[model] = counts
                by_route = {}
                for route, observed in totals.items():
                    # Oh-my-pi's recorded single-turn frame; held fixed in this experiment.
                    frame = 34 if route == "neon" else 31
                    gold = [observed[i] for i in test]
                    result_raw = scores([counts[i] + frame for i in test], gold)
                    values = {"fixed_frame": frame, "holdout": result_raw}
                    by_route[route] = values
                result["candidates"][model] = by_route
        result["gemma3_and_gemma4_raw_agreement"] = sum(
            a == b
            for a, b in zip(
                raw_counts["gemini-2.5-pro"],
                raw_counts["google/gemma-4-31B-it"],
                strict=True,
            )
        )
        result["user_message"] = {}
        for route in ("argon", "carbon", "hydrogen"):
            model = "gemini-4-" + route
            with Counter(model, cache=args.cache) as c:
                all_counts = [c.user_message(p) for p in prompts]
                observed = totals[route]
                profile = {
                    "model": model,
                    "method": all_counts[0]["method"],
                    "observed_tokens": sum(observed[i] for i in train),
                    "proxy_tokens": sum(all_counts[i]["tokens"] for i in train),
                }
                gold = [observed[i] for i in test]
                recorded = {
                    "profile": profile,
                    "holdout": scores([all_counts[i]["tokens"] for i in test], gold),
                    "calibrated_holdout": scores(
                        [c.user_message(prompts[i], profile)["tokens"] for i in test],
                        gold,
                    ),
                }
                if route == "hydrogen":
                    official = [r["prompt"] for r in upstream]
                    recorded["vertex_probes"] = scores(
                        [c.user_message(r["text"])["tokens"] for r in upstream],
                        official,
                    )
                    recorded["calibrated_vertex_probes"] = scores(
                        [
                            c.user_message(r["text"], profile)["tokens"]
                            for r in upstream
                        ],
                        official,
                    )
                result["user_message"][route] = recorded
        report["languages"][lang] = result
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
