"""Freeze independent raw counts for a new source of search agent histories."""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import search_cases as cases
import truth
from adapt_inputs import read
from build import digest
from cache_lab import json_out
from labels import EXACT, oracle
from residual_cases import pin
from traces import HERE, ISSUES, STEPS

PINS = HERE / "search_truth.json"


def path(k, i):
    return cases.BASE / k / f"reference-{i}.json"


def ids_file(k, i):
    return cases.BASE / k / f"ids-{i}.json"


def label(i, key):
    if i in truth.MODELS:
        encode = truth.encoder(i)
    else:
        count = oracle(i)
    episodes = cases.episodes(key)
    if i in truth.MODELS:
        seq = [[truth.ids(t, encode) for t in truth.requests(row)] for row in episodes]
        json_out(ids_file(key, i), seq)
        values = [[v[0] for v in x] for x in seq]
    else:
        values = [[count(t) for t in itertools.accumulate(row)] for row in episodes]
    assert (np.diff(values) > 0).all()
    json_out(path(key, i), values)
    print("counted", key, i, np.size(values), flush=True)


def meta():
    return {
        "selection": digest(cases.META),
        "encoders": digest(truth.ROUTES),
        "hf_controls": digest(HERE / "truth.json"),
        "counts": {
            k: {str(i): digest(path(k, i)) for i in EXACT} for k in cases.FORMATS
        },
        "ids": {
            k: {str(i): digest(ids_file(k, i)) for i in truth.MODELS}
            for k in cases.FORMATS
        },
    }


def targets(k, i):
    values = np.array(read(path(k, i)))
    assert values.shape == (ISSUES, STEPS + 1) and (np.diff(values) > 0).all()
    if i in truth.MODELS:
        seq = read(ids_file(k, i))
        np.testing.assert_array_equal(values, [[v[0] for v in row] for row in seq])
    return values


def check():
    assert read(PINS) == meta() and len(EXACT) == 19
    for k in cases.FORMATS:
        cases.episodes(k)
        for i in EXACT:
            targets(k, i)
    print(
        "verified",
        len(EXACT) * ISSUES * (STEPS + 1) * len(cases.FORMATS),
        "counts",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("label", "check"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--key", choices=cases.FORMATS)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.op == "label":
        for i in truth.MODELS:
            truth.verify(i)
        for k in (args.key,) if args.key else cases.FORMATS:
            cases.episodes(k)
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(partial(label, key=k), EXACT))
        if not all(path(k, i).is_file() for i in EXACT for k in cases.FORMATS):
            print("Label the other format to finish")
            raise SystemExit
        pin(PINS, meta())
    check()
