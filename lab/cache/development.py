"""Export the architecture screens separately from the locked comparison."""

import argparse
import csv
from collections import defaultdict
from statistics import median

from cache_lab import LAB, csv_out


def read(path):
    with (LAB / path).open(newline="") as f:
        return list(csv.DictReader(f))


def cells(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["method"]].append(r)
    return grouped


def overview():
    rows = []
    for label, source in (
        ("thermal", "thermal-trials/quality.csv"),
        ("trim", "trim/error.csv"),
        ("verified", "validation/accuracy.csv"),
    ):
        for k, block in cells(read(source)).items():
            worst = max(block, key=lambda r: float(r["wape"]))
            rows.append(
                {
                    "stage": label,
                    "method": k,
                    "cells": len(block),
                    "within5": sum(float(r["wape"]) <= 5 for r in block),
                    "median_wape": median(float(r["wape"]) for r in block),
                    "worst_wape": worst["wape"],
                    "group": worst["group"],
                    "profile": worst["profile"],
                }
            )
    csv_out("validation.csv", rows)
    export("thermal", "thermal-trials/quality.csv", "thermal-trials/dev-timing.csv")
    export("trim", "trim/error.csv", "trim/speed.csv")


def export(name, errors, speed, same=()):
    lookup = {(r["profile"], r["group"], r["method"]): r["wape"] for r in read(errors)}
    rows = []
    for r in read(speed):
        k = r["method"]
        key = r["profile"], r["group"], "compact" if k in same else k
        rows.append({**r, "wape": lookup[key]})
    csv_out(name + ".csv", rows)


def tags():
    checked = {
        (r["profile"], r["group"]): int(r["absolute"])
        for r in read("validation/accuracy.csv")
        if r["method"] == "compact"
    }
    rows = []
    data = read("tags/tag_errors.csv")
    for w in (2, 3, 4):
        block = [r for r in data if int(r["lanes"]) == w]
        if w == 3:
            for r in block:
                assert int(r["absolute"]) == checked[r["profile"], r["group"]]
        sums = {
            k: sum(int(r[k]) for r in block)
            for k in ("n", "segments", "hits", "false", "changed", "tokens", "absolute")
        }
        rows.append(
            dict(
                lanes=w,
                bits=block[0]["bits"],
                **sums,
                wape=round(100 * sums["absolute"] / sums["tokens"], 6),
                max_change=max(int(r["max_change"]) for r in block),
                worst_wape=max(float(r["wape"]) for r in block),
            )
        )
    csv_out("tags.csv", rows)


def compact():
    from engine import KERNELS, TINY

    export("engine", "engine/error.csv", "engine/timing.csv", KERNELS)
    rows = []
    for k, block in cells(read("engine/error.csv")).items():
        if k == "compact":
            size = 2112
        else:
            key, mode = TINY[k]
            size = 64 + (1 << int(key[1:])) // 1024 + (0, 2112, 1024, 32)[mode]
        worst = max(block, key=lambda r: float(r["wape"]))
        rows.append(
            dict(
                method=k,
                tables_kib=size,
                cells=len(block),
                within5=sum(float(r["wape"]) <= 5 for r in block),
                worst_wape=worst["wape"],
                worst_group=worst["group"],
                worst_profile=worst["profile"],
                **{
                    "o200k_" + r["group"]: r["wape"]
                    for r in block
                    if r["profile"] == "0"
                },
            )
        )
    csv_out("size.csv", rows)
    export("quartet", "quartet-screen/errors.csv", "quartet-screen/timing.csv")
    keep = ("129-512", "513-4096", "4097+")
    rows = [
        {
            key: r[key]
            for key in ("profile", "group", "method", "wape", "bias", "mae_tokens")
        }
        for r in read("quartet-screen/errors.csv")
        if r["group"] in keep
    ]
    csv_out("lengths.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", action="store_true")
    if not __debug__:
        raise RuntimeError("Use checks")
    args = parser.parse_args()
    overview()
    tags()
    if not args.initial:
        compact()
