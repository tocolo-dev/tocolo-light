"""Stress sampled intervals against full local counts, including periodic UTF-8."""

import argparse
from pathlib import Path
import random
import statistics
import tempfile

from accuracy import agreement, breakdown
from common import ROOT, require, write
from tocolo import Counter


def documents():
    rng = random.Random(68914)
    cases = [
        " " * 262144,
        "0" * 262144,
        " classification" * 20000,
        "🧪" * 65536,
        "A\r\n 🎧\t" * 20000,
        (" x ▁ /\u0301\t\n東京" * 6500),
        "a" + " \n\t\f" * 66000,
        "<prefix" + " " * 200000,
        "\u00a0\t" * 45000,
        " hello" * 35000 + "\n" * 250000,
        " \u200b " * 35000,
        "a" * 82000 + " ".join(["x"] * 9000),
    ]
    for i in range(15):
        pattern = "".join(
            rng.choice(
                [
                    "e\u0301",
                    "京",
                    "🎧",
                    " red",
                    "\t",
                    " ",
                    "💾",
                    "a",
                    "９",
                    "ẞ",
                    "\0",
                    "▁",
                    "…",
                    " <|endoftext|>",
                ]
            )
            for _ in range(27 + i)
        )
        cases.append((pattern * 2500)[:83000] + ".\r\n" + ("\t " * rng.randrange(3500)))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "target/verification/assets"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    texts = documents()
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "sample.txt"
        for model in [
            "gpt-4o",
            "text-embedding-3-small",
            "claude-opus-5-5",
            "claude-sonnet-4-6",
            "Qwen/Qwen3-8B",
            "BAAI/bge-m3",
            "gemini-2.5-pro",
        ]:
            with Counter(model, cache=str(args.cache)) as c:
                for case, text in enumerate(texts):
                    path.write_bytes(text.encode())
                    full = c.text(text)
                    require(
                        "missing_asset" not in full["method"],
                        f"install the tokenizer for {model}",
                    )
                    for window in [64, 257, 1024]:
                        options = dict(
                            window_bytes=window, min_strata=16, max_strata=64
                        )
                        result = c.estimate_sampled(text, **options)
                        require(
                            result == c.estimate_file_sampled(path, **options),
                            f"memory/file mismatch {model}/{case}/{window}",
                        )
                        if result["exact_fallback"]:
                            require(
                                result["tokens"] == full["tokens"],
                                "wrong fallback count",
                            )
                        rows.append(
                            dict(
                                model=model,
                                case=case,
                                window=window,
                                full=full["tokens"],
                                full_quality=full["quality"],
                                sample=result,
                            )
                        )
    sampled = [r for r in rows if not r["sample"]["exact_fallback"]]
    covered = sum(
        r["sample"]["lower_bound_95"] <= r["full"] <= r["sample"]["upper_bound_95"]
        for r in sampled
    )
    require(sampled, "no sampled estimates")
    mean_width = statistics.mean(r["sample"]["relative_error_95"] for r in sampled)
    scores = agreement((r["sample"]["tokens"], r["full"]) for r in sampled)
    write(
        args.output,
        dict(
            covered=covered,
            sampled=len(sampled),
            mean_relative_half_width=mean_width,
            reference="full local count, excluding exact fallbacks",
            agreement=scores,
            **breakdown(
                (r["full_quality"], r["sample"]["tokens"], r["full"]) for r in sampled
            ),
            rows=rows,
        ),
    )
    print(
        f"{covered}/{len(sampled)} covered, mean relative half-width {mean_width:.3%}, {len(rows) - len(sampled)} full-count fallbacks"
    )


if __name__ == "__main__":
    main()
