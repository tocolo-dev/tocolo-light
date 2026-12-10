"""Fit an optional proxy scale on paired text or complete single-user counts; score a separate JSONL holdout."""

import argparse
import json
from pathlib import Path

from lexcount import Counter, model_info


def records(path):
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "text" not in row or "tokens" not in row:
            raise ValueError(
                f"{path}:{lineno}: expected JSON object with 'text' and 'tokens' keys"
            )
        if (
            not isinstance(row["text"], str)
            or type(row["tokens"]) is not int
            or row["tokens"] < 0
        ):
            raise ValueError(
                f"{path}:{lineno}: expected string 'text' and nonnegative integer 'tokens'"
            )
        yield row


def fit(counter, model, train, holdout, *, user_message=False):
    count_tokens = counter.user_message if user_message else counter.text
    canonical = model_info(model)["id"]
    profile = {
        "model": canonical,
        "method": count_tokens(".")["method"],
        "observed_tokens": 0,
        "proxy_tokens": 0,
    }
    training_texts = set()
    for row in records(train):
        count = count_tokens(row["text"])
        if count["quality"] != "estimate":
            raise ValueError("Calibration requires estimate quality")
        training_texts.add(row["text"])
        profile["observed_tokens"] += row["tokens"]
        profile["proxy_tokens"] += count["tokens"]
    if min(profile["observed_tokens"], profile["proxy_tokens"]) <= 0:
        raise ValueError("Training requires positive token totals")
    absolute_error = calibrated_error = total = samples = 0
    for row in records(holdout):
        if row["text"] in training_texts:
            raise ValueError("The same text appears in training and holdout")
        total += row["tokens"]
        absolute_error += abs(count_tokens(row["text"])["tokens"] - row["tokens"])
        calibrated_error += abs(
            count_tokens(row["text"], profile)["tokens"] - row["tokens"]
        )
        samples += 1
    if not total:
        raise ValueError("Holdout requires positive token total")
    return {
        "profile": profile,
        "holdout_samples": samples,
        "baseline_wape": absolute_error / total,
        "calibrated_wape": calibrated_error / total,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("train", type=Path)
    p.add_argument("holdout", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--user-message",
        action="store_true",
        help="Use complete single-user request totals",
    )
    args = p.parse_args()
    with Counter(args.model, cache=args.cache) as c:
        print(
            json.dumps(
                fit(
                    c,
                    args.model,
                    args.train,
                    args.holdout,
                    user_message=args.user_message,
                ),
                indent=2,
            )
        )
