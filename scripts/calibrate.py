"""Fit an optional proxy scale on paired raw-text counts; score a separate JSONL holdout."""

import argparse
import json
from pathlib import Path

from lexcount import Counter


def records(path):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (
            not isinstance(row["text"], str)
            or type(row["tokens"]) is not int
            or row["tokens"] < 0
        ):
            raise ValueError("Expected text and a nonnegative integer tokens value")
        yield row


def fit(counter, model, train, holdout):
    profile = {
        "model": model,
        "method": counter.text("")["method"],
        "observed_tokens": 0,
        "proxy_tokens": 0,
    }
    training_texts = set()
    for row in records(train):
        count = counter.text(row["text"])
        if count["quality"] != "estimate":
            raise ValueError("Calibration applies to text proxies only")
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
        absolute_error += abs(counter.text(row["text"])["tokens"] - row["tokens"])
        calibrated_error += abs(
            counter.text(row["text"], profile)["tokens"] - row["tokens"]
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
    args = p.parse_args()
    with Counter(args.model, cache=args.cache) as c:
        print(json.dumps(fit(c, args.model, args.train, args.holdout), indent=2))
