"""Fit an optional proxy scale on paired text or complete single-user counts; score a separate JSONL holdout."""

import argparse
import json
from pathlib import Path


def records(path):
    # str.splitlines() would split valid JSON strings at U+0085, U+2028 and U+2029.
    with path.open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: {exc.msg}") from exc
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("text"), str)
                or type(row.get("tokens")) is not int
                or not 0 <= row["tokens"] < 1 << 64
            ):
                raise ValueError(
                    f"{path}:{lineno}: expected string 'text' and unsigned 64-bit 'tokens'"
                )
            yield row


def fit(counter, model, train, holdout, *, user_message=False):
    from tocolo import model_info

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
    if max(profile["observed_tokens"], profile["proxy_tokens"]) >= 1 << 64:
        raise ValueError("Training token totals must fit in unsigned 64 bits")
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
    from tocolo import Counter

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
